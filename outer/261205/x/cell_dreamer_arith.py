"""Cell Dreamer arithmetic v2, standalone adaptation of the supplied thesis model.
Default: reward-only Dreamer, categorical mod 10. Binary no-mod is optional.
Fixed supervised/RL and head RL controls share the same cell architecture.
FP32 Dreamer for numerical stability; small memory/world defaults for 4GB GPU.
Original Shapley reward objective is optional; terminal reward is default.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUS, LP, RP, VOCAB = 11, 14, 15, 32          # digit d -> token d + 1; PLUS, MINUS, TIMES = 11, 12, 13
POS, NEG, SEP, VAR0 = 16, 17, 18, 19           # SAT tokens: sign, clause end, variables 0..9


# ---------------------------------------------------------------------------------------------- task
def gen_expr(n_ops, rng, binary=False):
    """(tokens, value) of a random fully parenthesised expression with n_ops operations."""
    if n_ops == 0:
        d = rng.randrange(10)
        return [d + 1], d
    k = rng.randrange(n_ops)
    lt, lv = gen_expr(k, rng, binary)
    rt, rv = gen_expr(n_ops - 1 - k, rng, binary)
    op = rng.randrange(3)
    v = lv + rv if op == 0 else lv - rv if op == 1 else lv * rv
    if not binary:
        v %= 10
    return [LP] + lt + [PLUS + op] + rt + [RP], v


def tasks(B, n_ops, rng, device, binary=False):
    xs, ys = zip(*(gen_expr(n_ops, rng, binary) for _ in range(B)))
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


class Layout:
    """Which cell and which position inside it every token of the state has: cell 0 = the input text."""

    def __init__(self, l_in, n_cells, l_cell, device):
        self.cell_of = torch.cat([torch.zeros(l_in, dtype=torch.long),
                                  torch.arange(1, n_cells).repeat_interleave(l_cell)]).to(device)
        self.pos_of = torch.cat([torch.arange(l_in), torch.arange(l_cell).repeat(n_cells - 1)]).to(device)
        self.l_in, self.n = l_in, len(self.cell_of)


# ---------------------------------------------------------------------------------------------- networks
def block(d, heads, pre=True):
    return nn.TransformerEncoderLayer(d, heads, 4*d, dropout=0.0, activation="gelu", batch_first=True, norm_first=pre, layer_norm_eps=1e-5)


class Addr(nn.Module):
    """Embedding of a token's address: its cell and its position inside the cell."""

    def __init__(self, d, n_cells, max_len=512):
        super().__init__()
        self.cell, self.pos = nn.Embedding(n_cells, d), nn.Embedding(max_len, d)

    def forward(self, lay):
        return (self.cell(lay.cell_of) + self.pos(lay.pos_of))[None]


class Experts(nn.Module):
    def __init__(self, d, heads, n_exp, n_cells):
        super().__init__()
        self.blocks = nn.ModuleList(block(d, heads, pre=False) for _ in range(n_exp))
        self.addr = Addr(d, n_cells)

    def write(self, X, exp, cell, lay, valid=None):
        """X (B, N, d): contents; exp, cell (B,): rows with exp < 0 are left as they are. The chosen expert reads all
        cells and rewrites every token of the chosen cell (its change is added). Returns the new contents."""
        a = self.addr(lay)
        delta = torch.zeros_like(X)
        for e, blk in enumerate(self.blocks):
            rows = (exp == e).nonzero().squeeze(1)
            if len(rows) == 0:
                continue
            h = X[rows] + a
            pad = None if valid is None else ~valid[rows]
            delta = delta.index_put((rows,), (blk(h, src_key_padding_mask=pad) - h).to(X.dtype))
        tgt = (lay.cell_of[None, :] == cell[:, None])[..., None]
        return X + torch.where(tgt, delta, torch.zeros_like(delta))


class OutHead(nn.Module):
    def __init__(self, a):
        super().__init__()
        d = a.d
        self.addr = Addr(d, a.n_cells)
        self.q = nn.Parameter(torch.randn(1, 1, d))
        self.emb_norm = nn.LayerNorm(d, eps=1e-5)
        self.blocks = nn.ModuleList(block(d, a.heads, pre=False) for _ in range(a.head_layers))
        self.pooler = nn.Linear(d, d)
        self.out = nn.Linear(d, 1+(9**(max(a.ops_max, *a.test_ops)+1)).bit_length() if a.binary else 10)
        self.binary = a.binary

    def forward(self, X, lay, valid=None):
        h = self.emb_norm(torch.cat([self.q.expand(X.shape[0], -1, -1), X + self.addr(lay)], 1))
        pad = None if valid is None else torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        for b in self.blocks:
            h = b(h, src_key_padding_mask=pad)
        lo = self.out(torch.tanh(self.pooler(h[:, 0])))
        return lo[:, :1+bit_count(lay)] if self.binary else lo


class Reader(nn.Module):
    """[query] + [z] + [path] -> one block -> the query -> n_out numbers (heads, actor, critic)."""

    def __init__(self, d, heads, n_out):
        super().__init__()
        self.q, self.blk = nn.Parameter(torch.randn(1, 1, d) * 0.02), block(d, heads)
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, n_out)

    def forward(self, z, ptok, pmask):
        B = z.shape[0]
        h = torch.cat([self.q.expand(B, -1, -1), z, ptok], 1)
        pad = torch.cat([torch.zeros(B, 1 + z.shape[1], dtype=torch.bool, device=z.device), ~pmask], 1)
        return self.out(self.norm(self.blk(h, src_key_padding_mask=pad)[:, 0]))


class WorldModel(nn.Module):
    def __init__(self, a):
        super().__init__()
        d = a.d
        self.k = a.k_lat
        self.addr = Addr(d, a.n_cells)
        self.lat = nn.Parameter(torch.randn(1, a.k_lat, d) * 0.02)
        self.tmpl = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.enc = nn.ModuleList(block(d, a.heads) for _ in range(a.enc_blocks))
        self.dec = nn.ModuleList(block(d, a.heads) for _ in range(a.dec_blocks))
        self.tr = nn.ModuleList(block(d, a.heads) for _ in range(a.tr_blocks))
        self.e_exp, self.e_cell = nn.Embedding(a.n_exp, d), nn.Embedding(a.n_cells, d)
        self.e_step = nn.Embedding(a.t_max, d)
        self.act_mark = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.znorm, self.tnorm, self.dec_out = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, d)
        self.outcome, self.reward = Reader(d, a.heads, 1), Reader(d, a.heads, 1)

    def encode(self, X, lay):
        h = torch.cat([X + self.addr(lay), self.lat.expand(X.shape[0], -1, -1)], 1)
        for b in self.enc:
            h = b(h)
        return self.znorm(h[:, -self.k:])

    def decode(self, z, lay):
        t = (self.tmpl + self.addr(lay)).expand(z.shape[0], -1, -1)
        h = torch.cat([t, z], 1)
        for b in self.dec:
            h = b(h)
        return self.dec_out(h[:, :lay.n])

    def path_tokens(self, pe, pc):
        """(B, T1) expert / cell ids per step slot (-1 = no write) -> (B, T1, d); presence is a separate mask."""
        steps = torch.arange(pe.shape[1], device=pe.device)
        return self.e_exp(pe.clamp_min(0)) + self.e_cell(pc.clamp_min(0)) + self.e_step(steps)[None]

    def step(self, z, ptok, pmask, exp, cell, t):
        """The next z after (exp, cell) at step t, given z (B, k, d) and the path so far."""
        B = z.shape[0]
        act = (self.e_exp(exp) + self.e_cell(cell) + self.e_step(t))[:, None] + self.act_mark
        h = torch.cat([z, ptok, act], 1)
        no = torch.zeros(B, self.k, dtype=torch.bool, device=z.device)
        pad = torch.cat([no, ~pmask, no[:, :1]], 1)
        for b in self.tr:
            h = b(h, src_key_padding_mask=pad)
        return self.tnorm(h[:, :self.k])


class System(nn.Module):
    def __init__(self, a):
        super().__init__()
        g = torch.Generator().manual_seed(1234)
        self.register_buffer("tok", torch.randn(VOCAB, a.d, generator=g))     # fixed text embedding
        self.task = "arith"
        self.experts = Experts(a.d, a.heads, a.n_exp, a.n_cells)
        self.out = OutHead(a)
        self.wm = WorldModel(a)
        self.n_act = a.n_exp * a.n_cells + 1
        self.actor, self.critic = Reader(a.d, a.heads, self.n_act), Reader(a.d, a.heads, 1)


def embed(S, x):
    return S.tok[x]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------------------------- real episodes
def bit_count(lay):
    return (9**((lay.l_in-1)//4+1)).bit_length()


def weights(lo):
    return 2 ** torch.arange(lo.shape[-1]-1, device=lo.device, dtype=torch.long)


def target_bits(y, lo):
    return torch.cat([(y<0).unsqueeze(-1), (y.abs().unsqueeze(-1).bitwise_and(weights(lo)) != 0)], -1)


def decode(bits, lo):
    v = (bits[...,1:].long()*weights(lo)).sum(-1)
    return torch.where(bits[...,0].bool(), -v, v)


def greedy_answer(lo, a):
    return decode(lo>=0,lo) if a.binary else lo.argmax(-1)


def sample_answers(lo, a, G):
    lo = lo.float()
    if a.binary:
        dist = torch.distributions.Bernoulli(logits=lo)
        bits = dist.sample((G,)).transpose(0,1)
        lp = dist.log_prob(bits.transpose(0,1)).sum(-1).transpose(0,1)
        return decode(bits,lo), lp, dist.entropy().sum(-1).mean()/lo.shape[-1], bits
    lp = F.log_softmax(lo,-1)
    ans = torch.multinomial(lp.exp().detach(),G,replacement=True)
    return ans, lp.gather(1,ans), -(lp.exp()*lp).sum(-1).mean(), None


def reward_of(ans, y, a, bits=None, lo=None):
    exact = (ans == y[:,None]).float()
    if a.reward == 'bits':
        # Optional dense reward, NOT the exact-only RL protocol.
        match = (bits.bool() == target_bits(y,lo)[:,None,:]).float().mean(-1)
        return (1-a.shape_weight)*exact + a.shape_weight*match
    return exact


def group_rl(lo, y, a):
    ans, lp, ent, bits = sample_answers(lo,a,a.out_G)
    r = reward_of(ans,y,a,bits,lo)
    # Leave-one-out baseline avoids subtracting a sample's own reward.
    base = (r.sum(1,keepdim=True)-r)/(a.out_G-1) if a.out_G>1 else r.mean().expand_as(r)
    if a.out_G == 1 and len(y)>1:
        base = (r.sum()-r)/(len(y)-1)
    loss = -((r-base).detach()*lp).mean()-a.out_ent*ent
    return loss, r.detach(), ent.detach(), (ans==y[:,None]).float().mean().detach()


def sup_loss(lo,y,a,lay):
    if not a.binary:
        return F.cross_entropy(lo.float(),y)
    lo=lo.float()
    bce=F.binary_cross_entropy_with_logits(lo,target_bits(y,lo).float())
    scale=float(9**((lay.l_in-1)//4+1))
    p=lo.sigmoid()
    num=F.mse_loss((1-2*p[:,0])*(p[:,1:]*weights(lo).float()/scale).sum(-1),y.float()/scale)
    return bce if a.loss=='bce' else num if a.loss=='mse' else bce+num


def valid_cells(a, lay, pc, pm):
    if not a.mask_empty:
        return None
    # Include input and every cell written before the current state.
    c=lay.cell_of[None,None,:]
    return (lay.cell_of[None,:]==0) | ((pc[:,:,None]==c)&pm[:,:,None]).any(1)


def policy_mask(logits,a,step):
    act=torch.arange(logits.shape[-1],device=logits.device)
    forbidden=(step[...,None]>=a.t_max-1)&(act<logits.shape[-1]-1)
    forbidden=forbidden|((step[...,None]<a.min_writes)&(act==logits.shape[-1]-1))
    if not a.write_input:
        forbidden=forbidden|((act<logits.shape[-1]-1)&(act%a.n_cells==0))
    return logits.masked_fill(forbidden,-1e9)


@torch.no_grad()
def collect(S, a, x, y, greedy=False, skip_prob=0.0):
    B, dev = x.shape[0], x.device
    lay = Layout(x.shape[1], a.n_cells, a.l_cell, dev)
    T, T1, na = a.t_max, a.t_max - 1, S.n_act
    X = torch.cat([embed(S,x),torch.zeros(B,lay.n-lay.l_in,a.d,device=dev)],1)
    Xs=[X]
    pe=torch.full((B,T1),-1,dtype=torch.long,device=dev)
    pc=pe.clone(); pm=torch.zeros_like(pe,dtype=torch.bool)
    done=torch.zeros(B,dtype=torch.bool,device=dev)
    t_sub=torch.full((B,),T1,dtype=torch.long,device=dev)
    ans=torch.zeros(B,dtype=torch.long,device=dev)
    R=torch.zeros(B,device=dev)
    R_exact=torch.zeros_like(R)
    if not greedy:
        group_ans=torch.zeros(B,a.out_G,dtype=torch.long,device=dev)
        group_reward=torch.zeros(B,a.out_G,device=dev)
        group_bits=torch.zeros(B,a.out_G,1+bit_count(lay),dtype=torch.bool,device=dev) if a.binary else None
    for t in range(T):
        z=S.wm.encode(X,lay)
        logits=policy_mask(S.actor(z,S.wm.path_tokens(pe,pc),pm),a,torch.full((B,),t,device=dev))
        act=logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1),1).squeeze(1)
        sub=(act==na-1)&~done; wr=(act<na-1)&~done
        if sub.any():
            v=valid_cells(a,lay,pc[sub],pm[sub])
            lo=S.out(X[sub],lay,v)
            if greedy:
                ans[sub]=greedy_answer(lo,a)
                R[sub]=(ans[sub]==y[sub]).float(); R_exact[sub]=R[sub]
            else:
                aa,_,_,bb=sample_answers(lo,a,a.out_G)
                ans[sub]=aa[:,0]
                rr=reward_of(aa,y[sub],a,bb,lo)
                group_ans[sub]=aa; group_reward[sub]=rr
                if a.binary: group_bits[sub]=bb.bool()
                R[sub]=rr.mean(1)
                R_exact[sub]=(aa==y[sub,None]).float().mean(1)
            t_sub[sub]=t
        done|=sub
        if t<T1:
            if skip_prob: wr=wr&(torch.rand(B,device=dev)>=skip_prob)
            v=valid_cells(a,lay,pc,pm)
            e,c=act//a.n_cells,act%a.n_cells
            pe[:,t]=torch.where(wr,e,pe[:,t]); pc[:,t]=torch.where(wr,c,pc[:,t]); pm[:,t]=wr
            X=S.experts.write(X,torch.where(wr,e,-1),torch.where(wr,c,-1),lay,v)
        Xs.append(X)
        if bool(done.all()): break
    Xs += [X]*(T+1-len(Xs))
    ep=dict(X=torch.stack(Xs,1),pe=pe,pc=pc,pm=pm,t_sub=t_sub,ans=ans,R=R,R_exact=R_exact,y=y,lay=lay)
    if not greedy:
        ep.update(group_ans=group_ans,group_reward=group_reward,group_bits=group_bits)
    return ep


def slot_mask(pm, t):
    """Presence of the path for states at steps t (R,): slots < t of pm (R, T1)."""
    return pm & (torch.arange(pm.shape[1], device=pm.device)[None] < t[:, None])


# ---------------------------------------------------------------------------------------------- Shapley over steps
def coalitions(ep, M, seg):
    """Players = segments of seg consecutive written steps. keep: (B, M, P + 1, T1) which steps a coalition keeps:
    the first k players of each of M random orders, k = 0..P. Also the player of each step and the order."""
    pm, t_sub = ep["pm"], ep["t_sub"]
    B, T1 = pm.shape
    dev = pm.device
    present = pm & (torch.arange(T1, device=dev)[None] < t_sub[:, None])
    rank_in = present.long().cumsum(1) - 1
    player = torch.where(present, rank_in // seg, torch.full_like(rank_in, -1))
    n_pl = (present.sum(1) + seg - 1) // seg
    P = max(int(n_pl.max()), 1)
    noise = torch.rand(B, M, P, device=dev)
    noise = torch.where(torch.arange(P, device=dev)[None, None] < n_pl[:, None, None], noise, noise + 2.0)
    order = noise.argsort(-1)
    rank = order.argsort(-1)
    member = rank[:, :, None, :] < torch.arange(P + 1, device=dev)[None, None, :, None]     # (B, M, P+1, P)
    pl = player.clamp_min(0)
    keep = member.gather(-1, pl[:, None, None, :].expand(B, M, P + 1, T1)) & present[:, None, None, :]
    return keep, order, player, present, P


@torch.no_grad()
def latent_worth(S, a, ep, keep):
    """Outcome head after a latent rollout (transition only) of every coalition: (B, M, P + 1)."""
    B, M, P1, T1 = keep.shape
    lay = ep["lay"]
    z0 = S.wm.encode(ep["X"][:, 0], lay)
    Rn = B * M * P1
    rep = torch.arange(B, device=keep.device).repeat_interleave(M * P1)
    kp = keep.reshape(Rn, T1)
    pe, pc = ep["pe"][rep], ep["pc"][rep]
    ptok = S.wm.path_tokens(pe, pc)
    z = z0[rep]
    pm = torch.zeros(Rn, T1, dtype=torch.bool, device=keep.device)
    for t in range(T1):
        rows = kp[:, t].nonzero().squeeze(1)
        for i in range(0, len(rows), a.chunk):
            r = rows[i:i + a.chunk]
            z[r] = S.wm.step(z[r], ptok[r], pm[r], pe[r, t], pc[r, t], torch.full_like(r, t))
        pm[:, t] = kp[:, t]
    out = []
    for i in range(0, Rn, a.chunk):
        out.append(torch.sigmoid(S.wm.outcome(z[i:i + a.chunk], ptok[i:i + a.chunk], pm[i:i + a.chunk])))
    return torch.cat(out).view(B, M, P1)


@torch.no_grad()
def real_worth(S, a, ep, keep):
    """The same coalitions run for real (the experts on the real cells): the output head's P(right digit) (B, M, P+1)."""
    B, M, P1, T1 = keep.shape
    lay = ep["lay"]
    Rn = B * M * P1
    rep = torch.arange(B, device=keep.device).repeat_interleave(M * P1)
    kp = keep.reshape(Rn, T1)
    X = ep["X"][:, 0][rep]
    pe, pc = ep["pe"][rep], ep["pc"][rep]
    for t in range(T1):
        X = S.experts.write(X, torch.where(kp[:, t], pe[:, t], -1), torch.where(kp[:, t], pc[:, t], -1), lay, valid_cells(a,lay,pc,kp & (torch.arange(T1,device=kp.device)[None,:]<t)))
    lo=S.out(X,lay,valid_cells(a,lay,pc,kp)).float()
    y=ep["y"][rep]
    if a.binary:
        bt=target_bits(y,lo).float()
        l=F.binary_cross_entropy_with_logits(lo,bt,reduction="none")
        p_right=(-l.sum(-1)).exp()
        p_right=torch.where(y==0,(-l[:,1:].sum(-1)).exp(),p_right)
        if a.reward=="bits":
            p_right=(1-a.shape_weight)*p_right+a.shape_weight*(-l).exp().mean(-1)
    else:
        p_right=lo.softmax(-1).gather(1,y[:,None]).squeeze(1)
    return p_right.view(B, M, P1)


def shapley_credits(S, a, ep):
    """Credit of every written step (B, T1): its segment's Shapley value split equally among the segment's steps.
    Computed for the first --shap_eps episodes of the batch (credit_mask); the others get none."""
    B0 = ep["R"].shape[0]
    n = min(a.shap_eps, B0) if a.shap_eps else B0
    full = ep
    ep = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in ep.items()}
    keep, order, player, present, P = coalitions(ep, a.M, a.seg)
    w = latent_worth(S, a, ep, keep)
    B, M = w.shape[:2]
    gain = w[:, :, 1:] - w[:, :, :-1]
    phi = torch.zeros(B, P, device=w.device).scatter_add_(1, order.reshape(B, M * P), gain.reshape(B, M * P)) / M
    pl = player.clamp_min(0)
    cnt = torch.zeros(B, P, device=w.device).scatter_add_(1, pl, present.float())
    credit = torch.where(present, phi.gather(1, pl) / cnt.gather(1, pl).clamp_min(1), torch.zeros_like(phi[:, :1]))
    full["credit_mask"] = torch.arange(B0, device=credit.device) < n
    stats = {"credit_abs": round(float(credit[present].abs().mean()), 4) if present.any() else 0.0,
             "credit_pos": round(float((credit[present] > 0).float().mean()), 3) if present.any() else 0.0}
    credit = torch.cat([credit, torch.zeros(B0 - n, credit.shape[1], device=credit.device)])
    return credit, {**stats,
                    "worth_all_minus_none": round(float((w[:, 0, -1] - w[:, 0, 0]).mean()), 4)}


# ---------------------------------------------------------------------------------------------- learning
def states(ep, limit=0, keep_submit=False):
    """Real states up to 'submit': rows (b, t); with limit > 0 a random subset of that many (plus, with keep_submit,
    every 'submit' state)."""
    t_sub = ep["t_sub"]
    T = ep["X"].shape[1] - 1
    valid = torch.arange(T + 1, device=t_sub.device)[None] <= t_sub[:, None]
    bi, ti = valid.nonzero(as_tuple=True)
    if limit and len(bi) > limit:
        sub = ti == t_sub[bi]
        pick = torch.zeros(len(bi), dtype=torch.bool, device=bi.device)
        pick[torch.randperm(len(bi), device=bi.device)[:limit]] = True
        if keep_submit:
            pick |= sub
        bi, ti = bi[pick], ti[pick]
    return (bi, ti), valid


def wm_step(S, a, ep, opt):
    (bi, ti), valid = states(ep, a.wm_states, keep_submit=True)
    lay, T1 = ep["lay"], ep["pm"].shape[1]
    Xv = ep["X"][bi, ti]
    pmv = slot_mask(ep["pm"][bi], ti)
    ptv = S.wm.path_tokens(ep["pe"][bi], ep["pc"][bi])
    z = S.wm.encode(Xv, lay)
    l_rec = ((S.wm.decode(z, lay) - Xv) ** 2).mean() / (Xv.pow(2).mean() + 1e-6)
    slot = ti.clamp(max=T1 - 1)
    w = (ti < T1) & ep["pm"][bi, slot]
    l_tr = z.new_zeros(())
    if w.any():
        with torch.no_grad():
            z_next = S.wm.encode(ep["X"][bi[w], ti[w] + 1], lay)
        zp = S.wm.step(z[w], ptv[w], pmv[w], ep["pe"][bi[w], slot[w]], ep["pc"][bi[w], slot[w]], ti[w])
        l_tr = ((zp - z_next) ** 2).mean()
    sub = ti == ep["t_sub"][bi]
    l_out = F.binary_cross_entropy_with_logits(S.wm.outcome(z[sub], ptv[sub], pmv[sub]).squeeze(-1), ep["R"][bi[sub]])
    loss = l_rec + l_tr + l_out
    l_rw = z.new_zeros(())
    if a.credit == "shapley":
        prev = (ti - 1).clamp(min=0)
        arrived = (ti >= 1) & ep["pm"][bi, prev.clamp(max=T1 - 1)] & ep["credit_mask"][bi]
        tgt = torch.where(arrived, ep["credit"][bi, prev.clamp(max=T1 - 1)], torch.zeros_like(z[:, 0, 0]))
        has = ep["credit_mask"][bi]
        l_rw = ((S.wm.reward(z[has], ptv[has], pmv[has]).squeeze(-1) - tgt[has]) ** 2).mean() if has.any() \
            else z.new_zeros(())
        loss = loss + l_rw
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(S.wm.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        acc = ((S.wm.outcome(z[sub], ptv[sub], pmv[sub]).squeeze(-1) > 0).float() == ep["R"][bi[sub]]).float().mean()
    return {"wm_rec": round(float(l_rec.detach()), 4), "wm_trans": round(float(l_tr.detach()), 4),
            "wm_out_bce": round(float(l_out.detach()), 4), "wm_out_acc": round(float(acc), 3),
            "wm_reward_mse": round(float(l_rw.detach()), 5)}


def expert_step(S, a, ep, opt):
    """Each real write should maximise V of the state it leads to (V = reward of arriving + U); only experts learn."""
    pm, lay = ep["pm"], ep["lay"]
    bi, ti = pm.nonzero(as_tuple=True)
    if len(bi) == 0:
        return {}
    if len(bi) > a.wm_states:
        keep = torch.randperm(len(bi), device=bi.device)[:a.wm_states]
        bi, ti = bi[keep], ti[keep]
    Xn = S.experts.write(ep["X"][bi, ti], ep["pe"][bi, ti], ep["pc"][bi, ti], lay, valid_cells(a,lay,ep["pc"][bi],slot_mask(pm[bi],ti)))
    z = S.wm.encode(Xn, lay)
    pmn = slot_mask(pm[bi], ti + 1)
    pt = S.wm.path_tokens(ep["pe"][bi], ep["pc"][bi])
    v = S.critic(z, pt, pmn).squeeze(-1)
    if a.credit == "shapley":
        v = v + S.wm.reward(z, pt, pmn).squeeze(-1)
    loss = -v.mean()
    params = list(S.experts.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    opt.zero_grad(set_to_none=True)
    for p, g in zip(params, grads):
        p.grad = g
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    return {"expert_V": round(float(v.detach().mean()), 4)}


def out_step(S,a,ep,opt):
    ar=torch.arange(len(ep['y']),device=ep['y'].device)
    X=ep['X'][ar,ep['t_sub']]
    valid=valid_cells(a,ep['lay'],ep['pc'],ep['pm'])
    lo=S.out(X,ep['lay'],valid)
    # Replay the SAME sampled actions: the output policy has not changed since collect.
    lo=lo.float(); r=ep['group_reward']
    if a.binary:
        dist=torch.distributions.Bernoulli(logits=lo)
        lp=dist.log_prob(ep['group_bits'].float().transpose(0,1)).sum(-1).transpose(0,1)
        ent=dist.entropy().mean()
    else:
        logs=F.log_softmax(lo,-1)
        lp=logs.gather(1,ep['group_ans']); ent=-(logs.exp()*logs).sum(-1).mean()
    base=(r.sum(1,keepdim=True)-r)/(a.out_G-1)
    loss=-((r-base).detach()*lp).mean()-a.out_ent*ent
    exact=ep['R_exact'].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(S.out.parameters(),1.0)
    opt.step()
    return dict(out_loss=float(loss.detach()),out_entropy=float(ent.detach()),out_grad=float(grad),out_sample_acc=float(exact),out_reward=float(r.mean()))


def imagine_step(S, a, ep, opt_a, opt_c):
    """Actor and critic in imagination: from --starts random real states, H steps with the transition."""
    (bi, ti), _ = states(ep, a.starts)
    lay, T, T1, na = ep["lay"], a.t_max, a.t_max - 1, S.n_act
    with torch.no_grad():
        z = S.wm.encode(ep["X"][bi, ti], lay)
        pe, pc = ep["pe"][bi].clone(), ep["pc"][bi].clone()
        pm = slot_mask(ep["pm"][bi], ti)
        step = ti.clone()
        alive = torch.ones(len(bi), dtype=torch.bool, device=z.device)
        traj = []
        for h in range(a.H):
            ptok = S.wm.path_tokens(pe, pc)
            logits = policy_mask(S.actor(z, ptok, pm),a,step)
            forced = step >= T - 1
            act = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
            sub = (act == na - 1) & alive
            wr = (act < na - 1) & alive
            r = torch.zeros(len(bi), device=z.device)
            if a.credit == "terminal" and sub.any():
                r[sub] = torch.sigmoid(S.wm.outcome(z[sub], ptok[sub], pm[sub]).squeeze(-1))
            traj.append({"z": z, "pe": pe.clone(), "pc": pc.clone(), "pm": pm.clone(), "act": act,
                         "alive": alive.clone(), "forced": forced, "sub": sub, "step": step.clone()})
            if wr.any():
                rows = wr.nonzero().squeeze(1)
                e, c, s = act[rows] // a.n_cells, act[rows] % a.n_cells, step[rows]
                zn = S.wm.step(z[rows], ptok[rows], pm[rows], e, c, s)
                z = z.clone()
                z[rows] = zn
                pe[rows, s], pc[rows, s], pm[rows, s] = e, c, True
                if a.credit == "shapley":
                    r[rows] = S.wm.reward(zn, S.wm.path_tokens(pe[rows], pc[rows]), pm[rows]).squeeze(-1)
                step = step + wr.long()
            traj[-1]["r"] = r
            alive = alive & ~sub
            if not bool(alive.any()):
                break
        last = {"z": z, "pe": pe, "pc": pc, "pm": pm, "alive": alive}
    Hn = len(traj)
    allz = torch.cat([s["z"] for s in traj] + [last["z"]])
    allpt = S.wm.path_tokens(torch.cat([s["pe"] for s in traj] + [last["pe"]]),
                             torch.cat([s["pc"] for s in traj] + [last["pc"]])).detach()
    allpm = torch.cat([s["pm"] for s in traj] + [last["pm"]])
    U = S.critic(allz, allpt, allpm).squeeze(-1).view(Hn + 1, -1)
    Ud = U.detach()
    nxt = Ud[Hn] * last["alive"].float()
    targets = [None] * Hn
    for h in range(Hn - 1, -1, -1):
        s = traj[h]
        cont = s["r"] + a.gamma * ((1 - a.lam) * Ud[h + 1] + a.lam * nxt)
        tgt = torch.where(s["sub"], s["r"], cont)
        targets[h] = tgt
        nxt = tgt
    tg = torch.stack(targets)
    mask = torch.stack([s["alive"] for s in traj]).float()
    l_c = (mask * (U[:Hn] - tg) ** 2).sum() / mask.sum().clamp_min(1)
    opt_c.zero_grad(set_to_none=True)
    l_c.backward()
    torch.nn.utils.clip_grad_norm_(S.critic.parameters(), 1.0)
    opt_c.step()
    logits = S.actor(allz[:Hn * len(bi)], allpt[:Hn * len(bi)], allpm[:Hn * len(bi)]).view(Hn, len(bi), -1)
    forced = torch.stack([s["forced"] for s in traj])
    logits = policy_mask(logits,a,torch.stack([s["step"] for s in traj]))
    logp_all = F.log_softmax(logits, -1)
    acts = torch.stack([s["act"] for s in traj])
    logp = logp_all.gather(-1, acts[..., None]).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1)
    adv = (tg - Ud[:Hn])
    free = mask * (~forced).float()
    l_a = -((free * logp * adv).sum() + a.ent * (free * ent).sum()) / free.sum().clamp_min(1)
    opt_a.zero_grad(set_to_none=True)
    l_a.backward()
    torch.nn.utils.clip_grad_norm_(S.actor.parameters(), 1.0)
    opt_a.step()
    return {"critic_loss": round(float(l_c.detach()), 5), "imag_return": round(float(tg[0].mean()), 4),
            "actor_entropy": round(float(((free * ent).sum() / free.sum().clamp_min(1)).detach()), 3)}


@torch.no_grad()
def worth_check(S, a, ep, n=8):
    """How well the latent rollouts predict the real outcome of coalitions (a diagnostic only)."""
    sub = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in ep.items()}
    keep, _, _, present, _ = coalitions(sub, 2, a.seg)
    if not present.any():
        return {}
    lw3, rw3 = latent_worth(S, a, sub, keep), real_worth(S, a, sub, keep)
    lw, rw = lw3.flatten(), rw3.flatten()
    corr = float(torch.corrcoef(torch.stack([lw, rw]))[0, 1]) if lw.std() > 0 and rw.std() > 0 else float("nan")
    dl, dr = (lw3[..., 1:] - lw3[..., :-1]).flatten(), (rw3[..., 1:] - rw3[..., :-1]).flatten()
    nz = dr.abs() > 1e-3
    sign = float(((dl > 0) == (dr > 0))[nz].float().mean()) if nz.any() else float("nan")
    return {"worth_corr": round(corr, 3), "worth_abs_err": round(float((lw - rw).abs().mean()), 3),
            "gain_sign_right": round(sign, 3), "gain_nonzero": int(nz.sum())}



def fixed_forward(S,a,x):
    B=x.size(0)
    lay=Layout(x.size(1),a.n_cells,a.l_cell,x.device)
    X=torch.cat([embed(S,x),torch.zeros(B,lay.n-lay.l_in,a.d,device=x.device)],1)
    valid=(lay.cell_of[None,:]==0).expand(B,-1) if a.mask_empty else None
    if a.mode!='head_rl' and a.mode!='head_sup':
        for t in range(a.fixed_steps):
            e=torch.full((B,),t%a.n_exp,device=x.device,dtype=torch.long)
            c=torch.full_like(e,1+t%(a.n_cells-1))
            X=S.experts.write(X,e,c,lay,valid)
            if valid is not None: valid=valid|(lay.cell_of[None,:]==c[:,None])
    return S.out(X,lay,valid),lay


def one_op_table(a,dev):
    xs,ys=[],[]
    for op in range(3):
        for x in range(10):
            for y in range(10):
                v=x+y if op==0 else x-y if op==1 else x*y
                xs.append([LP,x+1,PLUS+op,y+1,RP]); ys.append(v if a.binary else v%10)
    return torch.tensor(xs,device=dev),torch.tensor(ys,device=dev)


@torch.no_grad()
def eval_one(S,a,x,y):
    preds=[]; writes=[]
    for i in range(0,len(y),a.eval_batch):
        xx,yy=x[i:i+a.eval_batch],y[i:i+a.eval_batch]
        if a.mode=='dreamer':
            ep=collect(S,a,xx,yy,greedy=True)
            preds.append(ep['ans']); writes.append(ep['pm'].sum(1))
        else:
            lo,_=fixed_forward(S,a,xx)
            preds.append(greedy_answer(lo,a)); writes.append(torch.full_like(yy,0 if a.mode.startswith('head') else a.fixed_steps))
    p=torch.cat(preds); correct=p==y; err=p.double()-y.double()
    return dict(acc=float(correct.float().mean()), count=int(correct.sum()), distinct=int(p.unique().numel()), mae=float(err.abs().mean()), rmse=float(err.square().mean().sqrt()), writes=float(torch.cat(writes).float().mean()), pred_hist=torch.bincount(p,minlength=10).tolist() if not a.binary else None),correct


def run(a):
    if not (a.n_cells>=2 and a.n_exp>=1 and a.t_max>=2 and 0<=a.min_writes<a.t_max and a.out_G>=2 and 1<=a.ops_min<=a.ops_max and a.d%a.heads==0 and a.wm_states>0 and a.starts>0 and a.updates>0 and a.every>0 and a.batch>0 and a.eval_batch>0 and a.n_test>0 and a.head_layers>0 and a.fixed_steps>0 and a.H>0 and a.replay>=1 and a.M>=1 and a.seg>=1 and a.chunk>0):
        raise ValueError('Invalid settings; out_G >= 2 is required for group RL.')
    if a.reward=='bits' and not a.binary: raise ValueError('--reward bits requires --binary')
    if not 0<=a.shape_weight<=1: raise ValueError('shape_weight must be in [0,1]')
    if not all(n in a.test_ops for n in range(a.ops_min,a.ops_max+1)): raise ValueError('test_ops must cover training lengths')
    if max(a.ops_max,*a.test_ops)>18 or min(a.test_ops)<1: raise ValueError('Supported operation counts: 1..18 (int64 output).')
    torch.manual_seed(a.seed)
    dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if dev.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    if dev.type=='cuda': torch.backends.cuda.matmul.allow_tf32=True
    S=System(a).to(dev)
    if a.init_from:
        checkpoint=torch.load(a.init_from,map_location=dev,weights_only=True)
        state=checkpoint['model']
        sub={k:v for k,v in state.items() if k.startswith(('experts.','out.')) or k=='tok'}
        S.load_state_dict(sub,strict=False)
    opts={}
    if a.mode=='dreamer':
        for key,m in [('wm',S.wm),('experts',S.experts),('out',S.out),('actor',S.actor),('critic',S.critic)]:
            opts[key]=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=a.wd)
    else:
        p=list(S.out.parameters())+(list(S.experts.parameters()) if a.mode.startswith('fixed') else [])
        opts['fixed']=torch.optim.AdamW(p,lr=a.lr,weight_decay=a.wd)
    rng=random.Random(a.seed)
    streams={n:random.Random(a.seed+1_000_003*(n+1)+137) for n in range(a.ops_min,a.ops_max+1)}
    trng=random.Random(12345)
    tests={n:tasks(a.n_test,n,trng,dev,a.binary) for n in a.test_ops}
    table=one_op_table(a,dev)
    root=Path(a.out)/f'{a.mode}_{"binary" if a.binary else "mod10"}_{a.credit}_{a.reward}_seed{a.seed}_{time.time_ns()}'
    root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(vars(a),indent=2))
    sizes={k:n_params(m) for k,m in [('experts',S.experts),('out',S.out),('wm',S.wm),('actor',S.actor),('critic',S.critic)]}
    print(f'CELL DREAMER ARITH | {a.mode} | {"binary/no-mod" if a.binary else "mod10"} | reward={a.reward} | credit={a.credit} | {dev} FP32 | params={sizes}',flush=True)
    print(f'Output: {root}\nA=curriculum ceiling; table=300 elementary cases; sample=sampled exact accuracy; greedy=deterministic test; val=ops {a.test_ops}; all percentages.',flush=True)
    replay=[]; active=a.ops_min if a.curriculum else a.ops_max; streak=0; first=None; best=-1.; promotions=[]
    t0=time.monotonic(); stats={}; cnt=0; exposure={n:0 for n in streams}
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats(dev)
    with (root/'metrics.jsonl').open('w',encoding='utf-8') as log, (root/'metrics.csv').open('w',newline='',encoding='utf-8') as csvf:
        fields=['step','active','train_sample','train_greedy','train_reward','train_loss','table','plus','minus','mul','id','ood','writes','mae','rmse','wm_rec','wm_trans','wm_out_bce','critic_loss','imag_return','actor_entropy','out_entropy','expert_V','worth_corr','gain_sign_right','vram_mib','seconds']+[f'ops_{n}' for n in a.test_ops]
        writer=csv.DictWriter(csvf,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
        for u in range(1,a.updates+1):
            lr=a.lr*min(1.,u/max(1,a.warmup))
            for opt in opts.values():
                for g in opt.param_groups:g['lr']=lr
            n=rng.randint(a.ops_min,active); x,y=tasks(a.batch,n,streams[n],dev,a.binary); exposure[n]+=len(y)
            d={}
            if a.mode=='dreamer':
                ep=collect(S,a,x,y)
                d.update(train_sample=float(ep['R_exact'].mean()),train_reward=float(ep['R'].mean()),train_writes=float(ep['pm'].sum(1).float().mean()))
                if a.credit=='shapley':
                    ep['credit'],sd=shapley_credits(S,a,ep); d.update(sd)
                replay=(replay+[ep])[-a.replay:]
                d.update(wm_step(S,a,ep,opts['wm']))
                if len(replay)>1: wm_step(S,a,replay[rng.randrange(len(replay)-1)],opts['wm'])
                d.update(expert_step(S,a,ep,opts['experts']))
                d.update(out_step(S,a,ep,opts['out']))
                d.update(imagine_step(S,a,ep,opts['actor'],opts['critic']))
                d['train_loss']=d['out_loss']
            else:
                lo,lay=fixed_forward(S,a,x)
                d['train_greedy']=float((greedy_answer(lo.detach(),a)==y).float().mean())
                if a.mode.endswith('sup'):
                    loss=sup_loss(lo,y,a,lay)
                else:
                    loss,r,ent,exact=group_rl(lo,y,a)
                    d.update(train_sample=float(exact),train_reward=float(r.mean()),out_entropy=float(ent))
                opt=opts['fixed']; opt.zero_grad(set_to_none=True); loss.backward()
                d['grad']=float(torch.nn.utils.clip_grad_norm_(p,1.)); opt.step(); d['train_loss']=float(loss.detach())
            if not all(math.isfinite(v) for v in d.values()): raise RuntimeError(f'Non-finite training metrics at {u}: {d}')
            for k,v in d.items():stats[k]=stats.get(k,0.)+v
            cnt+=1
            if u%a.every and u!=a.updates: continue
            S.eval()
            ev={n:eval_one(S,a,*tests[n])[0] for n in a.test_ops if n<=a.ops_max or u==a.updates}
            probe,ok=eval_one(S,a,*table)
            if a.mode=='dreamer' and a.credit=='shapley' and a.worth_diag:
                diag=worth_check(S,a,ep,n=min(4,a.batch)); d.update(diag)
            else: diag={}
            S.train()
            count=probe['count']; per=[float(ok[i:i+100].float().mean()) for i in (0,100,200)]
            if count==300 and first is None:first=u
            idacc=sum(ev[k]['acc'] for k in range(a.ops_min,a.ops_max+1))/(a.ops_max-a.ops_min+1)
            ood=[v['acc'] for k,v in ev.items() if k>a.ops_max]
            mastered=count==300 and all(ev[k]['acc']>=a.cur_thresh for k in range(a.ops_min,active+1))
            streak=streak+1 if mastered else 0
            promote=a.curriculum and streak>=a.cur_patience and active<a.ops_max and u<a.updates
            rec={k:v/cnt for k,v in stats.items()}
            rec.update(diag,step=u,active=active,table=count,plus=per[0],minus=per[1],mul=per[2],id=idacc,ood=sum(ood)/len(ood) if ood else None,writes=probe['writes'],mae=probe['mae'],rmse=probe['rmse'],vram_mib=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else 0,seconds=time.monotonic()-t0,eval=ev,probe=probe,exposure=dict(exposure),promote=bool(promote),lr=lr)
            for k,v in ev.items():rec[f'ops_{k}']=v['acc']
            # Diagnostic NaN (undefined correlation) is recorded as null.
            rec={k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in rec.items()}
            log.write(json.dumps(rec,allow_nan=False)+'\n'); log.flush(); writer.writerow(rec); csvf.flush()
            def f(k,scale=1):return '--' if rec.get(k) is None else f'{rec[k]*scale:.3g}'
            val=' '.join(f'{100*ev[k]["acc"]:5.1f}' if k in ev else '   --' for k in a.test_ops if k<=a.ops_max or u==a.updates)
            line=f'[{u:5d}/{a.updates}] A={active} | sample={f("train_sample",100)} greedy={f("train_greedy",100)} ID={100*idacc:5.1f} | table={count:3d}/300 [+{100*per[0]:5.1f} -{100*per[1]:5.1f} *{100*per[2]:5.1f}] | val[{val}] | loss={f("train_loss")} MAE={probe["mae"]:.3g}'
            if a.mode=='dreamer':line+=f' | writes={probe["writes"]:.2f} wm={f("wm_rec")}/{f("wm_trans")}/{f("wm_out_bce")} V={f("expert_V")} ret={f("imag_return")} ent={f("out_entropy")}/{f("actor_entropy")}'
            else: line+=f' | grad={f("grad")} ent={f("out_entropy")}'
            line+=f' | OOD={f("ood",100)} VRAM={rec["vram_mib"]:.0f}M {rec["seconds"]:.1f}s'+(f' | next={active+1}' if promote else '')
            print(line,flush=True)
            if a.save:
                checkpoint=dict(model=S.state_dict(),config=vars(a),step=u)
                torch.save(checkpoint,root/'last.pt')
                if idacc>best:torch.save(checkpoint,root/'best.pt')
            best=max(best,idacc)
            if promote:active+=1;streak=0;promotions.append([u,active])
            stats={};cnt=0
    (root/'result.json').write_text(json.dumps(dict(final=rec,first_perfect=first,promotions=promotions,best_id=best),indent=2,allow_nan=False))
    print(f'DONE | first 300/300={first} | promotions={promotions} | {root}',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['dreamer','fixed_sup','fixed_rl','head_sup','head_rl'],default='dreamer')
    p.add_argument('--binary',action='store_true',help='signed integer output without modulo')
    p.add_argument('--reward',choices=['exact','bits'],default='exact')
    p.add_argument('--loss',choices=['hybrid','bce','mse'],default='hybrid',help='supervised binary control only')
    p.add_argument('--shape_weight',type=float,default=.5)
    p.add_argument('--credit',choices=['terminal','shapley'],default='terminal')
    p.add_argument('--device',default='auto');p.add_argument('--out',default='runs/cell_dreamer_arith')
    p.add_argument('--init_from',default='',help='optional supervised warm start; not from-scratch RL')
    for name,value in dict(updates=25000,batch=32,eval_batch=64,every=250,n_test=128,seed=0,d=128,heads=4,n_exp=2,n_cells=4,l_cell=2,k_lat=8,enc_blocks=2,dec_blocks=2,tr_blocks=2,head_layers=1,t_max=7,min_writes=1,fixed_steps=6,wm_states=32,starts=32,H=6,replay=2,out_G=16,warmup=500,ops_min=1,ops_max=6,cur_patience=2,M=2,seg=1,shap_eps=4,chunk=32).items():p.add_argument('--'+name,type=int,default=value)
    for name,value in dict(lr=3e-4,wd=.01,cur_thresh=.99,gamma=.99,lam=.95,ent=.01,out_ent=.001).items():p.add_argument('--'+name,type=float,default=value)
    for name,value in dict(curriculum=1,mask_empty=1,write_input=0,save=1,worth_diag=0).items():p.add_argument('--'+name,type=int,choices=[0,1],default=value)
    p.add_argument('--test_ops',type=lambda s:[int(x) for x in s.split(',')],default=list(range(1,11)))
    return p


if __name__=='__main__':
    run(parser().parse_args())
