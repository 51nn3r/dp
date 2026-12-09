"""The thesis model (2026-12-04, the author's architecture): cells + a pool of attention-block experts + a deterministic
latent world model, trained as Dreamer; Shapley credit of the actor's steps from latent rollouts of the world model.

Task (arithmetic trees): a fully parenthesised expression over digits 0-9 with + - x, value mod 10. The expression is
the text of cell 0; cells 1..n-1 start empty (zero tokens). Reward: 1 if the submitted digit is right, else 0.

System (the actor):
  every step the actor picks (expert, cell) or "submit"; the expert, one attention block over the tokens of all cells,
  rewrites every token of the chosen cell (residual: its change is added); "submit" passes all cells to the output
  head, which says the digit. At step t_max - 1 only "submit" is left.
World model (deterministic):
  encoder     [tokens of all cells] + [k latent tokens] -> blocks -> keep the k tokens: z
  path        one token per executed step: which expert, which cell, which step
  decoder     [template tokens, one per cell token] + [z] -> blocks -> the cells back (trains the encoder)
  transition  [z] + [path] + [action] -> blocks -> next z (fitted to the encoder of the next real cells)
  heads       outcome: P(right) if the answer is submitted now; reward: the reward of arriving in a state
Learning:
  world model on real episodes (the newest batch and one from a small replay of recent batches);
  actor (choice of expert / cell / submit) and critic U (the rewards still to come) in imagination with the
  transition, policy gradient with U as the baseline, lambda-returns;
  experts in real runs: a write should maximise V of the state it leads to, V = reward of arriving + U
  (gradient through the encoder; only the experts are updated by it);
  output head: policy gradient on the real reward of --out_G answers sampled at the submit state (group mean as the
  baseline) with an entropy bonus --out_ent (2026-12-04: one answer + entropy 0.01 collapsed to one digit).
Credit (--credit):
  terminal  writes earn 0 in imagination, "submit" earns the outcome head's P(right)
  shapley   writes earn the reward head's prediction, fitted to Shapley credits of the real steps: players =
            segments of --seg steps; a coalition keeps its steps and skips the others (state left as it was, the
            step absent from the path); worth = outcome head after a latent rollout with the transition; --M random
            orders; a segment's value is split equally among its steps; "submit" earns 0
Arms: cells (the model); tf_rl / tf_sup (a plain transformer reading the expression: policy gradient / labels).
  python3 cell_dreamer.py --arm cells --credit shapley --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUS, LP, RP, VOCAB = 11, 14, 15, 32          # digit d -> token d + 1; PLUS, MINUS, TIMES = 11, 12, 13
POS, NEG, SEP, VAR0 = 16, 17, 18, 19           # SAT tokens: sign, clause end, variables 0..9


# ---------------------------------------------------------------------------------------------- task
def gen_expr(n_ops, rng, mod=0):
    """(tokens, value) of a random fully parenthesised expression with n_ops operations; mod > 0: every result is
    taken modulo mod, mod = 0: the exact integer."""
    if n_ops == 0:
        d = rng.randrange(10)
        return [d + 1], d
    k = rng.randrange(n_ops)
    lt, lv = gen_expr(k, rng, mod)
    rt, rv = gen_expr(n_ops - 1 - k, rng, mod)
    op = rng.randrange(3)
    v = lv + rv if op == 0 else lv - rv if op == 1 else lv * rv
    return [LP] + lt + [PLUS + op] + rt + [RP], v % mod if mod else v


def n_bits(n_ops):
    """Magnitude bits enough for any expression with n_ops operations (|value| <= 9^(n_ops+1))."""
    return (9 ** (n_ops + 1)).bit_length()


def to_bits(vals, n_ops, K, device):
    """Exact integers -> (B, 1 + K) float: sign, then magnitude bits (least significant first); bits above
    n_bits(n_ops) are -1 (masked: impossible for this length)."""
    k = n_bits(n_ops)
    rows = [[float(v < 0)] + [float((abs(v) >> i) & 1) for i in range(k)] + [-1.0] * (K - k) for v in vals]
    return torch.tensor(rows, device=device)


def from_bits(row):
    """One (1 + K) row of hard bits (masked = -1) -> the integer (for printing)."""
    r = [int(v) for v in row.tolist()]
    m = sum(1 << i for i, b in enumerate(r[1:]) if b == 1)
    return -m if r[0] == 1 else m


def soft_reward(lo, y):
    """The author's soft reward: exp(-mean BCE of the answer bits) over the unmasked bits (1 = all bits certain and
    right). lo: (B, 1 + K) logits, y: (B, 1 + K) from to_bits."""
    m = (y >= 0).float()
    bce = F.binary_cross_entropy_with_logits(lo, y.clamp_min(0), reduction="none")
    return torch.exp(-(bce * m).sum(-1) / m.sum(-1))


def exact_bits(lo, y):
    return (((lo > 0).float() == y) | (y < 0)).all(-1).float()


def tasks(B, n_ops, rng, device, mod=0, bits=0):
    """bits > 0 (with mod 0): answers as to_bits(..., K=bits)."""
    if bits:
        xs, ys = zip(*(gen_expr(n_ops, rng, 0) for _ in range(B)))
        return torch.tensor(xs, device=device), to_bits(ys, n_ops, bits, device)
    xs, ys = zip(*(gen_expr(n_ops, rng, mod) for _ in range(B)))
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


def one_op_table(device, bits=0):
    """All 300 one-operation expressions (a op b), answers mod 10 (bits > 0: exact, as to_bits)."""
    xs, ys = [], []
    for op in range(3):
        for p in range(10):
            for q in range(10):
                v = p + q if op == 0 else p - q if op == 1 else p * q
                xs.append([LP, p + 1, PLUS + op, q + 1, RP])
                ys.append(v if bits else v % 10)
    if bits:
        return torch.tensor(xs, device=device), to_bits(ys, 1, bits, device)
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


def sat_tasks(B, n_vars, rng, device, balance=1):
    """Random 3-SAT with n_vars variables and round(4.26 n) clauses; answer 1 = satisfiable. balance 1: half of the
    batch satisfiable, half not (rejection sampling; for small n most formulas are satisfiable). Text: per clause
    [sign var] x 3 + SEP."""
    if not balance:
        return sat_raw(B, n_vars, rng, device)
    xs, ys, need = [], [], {0: B // 2, 1: B - B // 2}
    while need[0] or need[1]:
        x, y = sat_raw(max(B, 64), n_vars, rng, device)
        for lab in (0, 1):
            idx = (y == lab).nonzero().squeeze(1)[:need[lab]]
            xs.append(x[idx])
            ys.append(y[idx])
            need[lab] -= len(idx)
    x, y = torch.cat(xs), torch.cat(ys)
    perm = torch.tensor(rng.sample(range(B), B), device=device)
    return x[perm], y[perm]


def sat_raw(B, n_vars, rng, device):
    m = round(4.26 * n_vars)
    var = torch.tensor([[rng.sample(range(n_vars), 3) for _ in range(m)] for _ in range(B)], device=device)   # (B,m,3)
    neg = torch.tensor([[[rng.random() < 0.5 for _ in range(3)] for _ in range(m)] for _ in range(B)], device=device)
    A = ((torch.arange(2 ** n_vars, device=device)[:, None] >> torch.arange(n_vars, device=device)[None]) & 1).bool()
    val = A[:, var]                                                     # (2^n, B, m, 3)
    lit = val ^ neg[None]
    sat = lit.any(-1).all(-1).any(0)                                    # (B,)
    tok = torch.stack([torch.where(neg, NEG, POS), VAR0 + var], -1).flatten(-2)      # (B, m, 6)
    tok = torch.cat([tok, torch.full((B, m, 1), SEP, device=device)], -1).flatten(1)
    return tok, sat.long()


class Cifar:
    """CIFAR-10 (binary version) as 64 patch tokens of 4x4x3 pixels; answer = the class."""

    def __init__(self, data, device):
        from pathlib import Path

        def read(names):
            xs, ys = [], []
            for n in names:
                raw = torch.frombuffer(bytearray(Path(data, n).read_bytes()), dtype=torch.uint8).view(-1, 3073)
                ys.append(raw[:, 0].long())
                xs.append(raw[:, 1:].view(-1, 3, 32, 32))
            return torch.cat(xs).to(device), torch.cat(ys).to(device)
        self.xtr, self.ytr = read([f"data_batch_{i}.bin" for i in range(1, 6)])
        self.xte, self.yte = read(["test_batch.bin"])

    @staticmethod
    def patches(img):
        x = img.float() / 127.5 - 1
        x = x.unfold(2, 4, 4).unfold(3, 4, 4)                           # (B, 3, 8, 8, 4, 4)
        return x.permute(0, 2, 3, 1, 4, 5).reshape(len(img), 64, 48)

    def sample(self, B, gen_rng, test=False):
        X, Y = (self.xte, self.yte) if test else (self.xtr, self.ytr)
        idx = torch.tensor([gen_rng.randrange(len(X)) for _ in range(B)], device=X.device)
        return self.patches(X[idx]), Y[idx]


class Layout:
    """Which cell and which position inside it every token of the state has: cell 0 = the input text."""

    def __init__(self, l_in, n_cells, l_cell, device):
        self.cell_of = torch.cat([torch.zeros(l_in, dtype=torch.long),
                                  torch.arange(1, n_cells).repeat_interleave(l_cell)]).to(device)
        self.pos_of = torch.cat([torch.arange(l_in), torch.arange(l_cell).repeat(n_cells - 1)]).to(device)
        self.l_in, self.n = l_in, len(self.cell_of)


# ---------------------------------------------------------------------------------------------- networks
BLOCK = {"norm_first": True, "activation": "relu"}     # main() sets it from --ln / --act; other scripts keep this


def block(d, heads, dropout=0.0):
    return nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout, batch_first=True, layer_norm_eps=1e-5,
                                      **BLOCK)


class Addr(nn.Module):
    """Embedding of a token's address: its cell and its position inside the cell."""

    def __init__(self, d, n_cells, max_len=512):
        super().__init__()
        self.cell, self.pos = nn.Embedding(n_cells, d), nn.Embedding(max_len, d)

    def forward(self, lay):
        return (self.cell(lay.cell_of) + self.pos(lay.pos_of))[None]


class Experts(nn.Module):
    def __init__(self, d, heads, n_exp, n_cells, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(block(d, heads, dropout) for _ in range(n_exp))
        self.addr = Addr(d, n_cells)

    def write(self, X, exp, cell, lay):
        """X (B, N, d): contents; exp, cell (B,): rows with exp < 0 are left as they are. The chosen expert reads all
        cells and rewrites every token of the chosen cell (its change is added). Returns the new contents."""
        a = self.addr(lay)
        delta = torch.zeros_like(X)
        for e, blk in enumerate(self.blocks):
            rows = (exp == e).nonzero().squeeze(1)
            if len(rows) == 0:
                continue
            h = X[rows] + a
            delta = delta.index_put((rows,), blk(h) - h)
        tgt = (lay.cell_of[None, :] == cell[:, None])[..., None]
        return X + torch.where(tgt, delta, torch.zeros_like(delta))


class OutHead(nn.Module):
    """'submit': all cells (empty ones are zero tokens) -> one block -> the digit."""

    def __init__(self, d, heads, n_cells, dropout=0.0, n_out=10):
        super().__init__()
        self.addr, self.q = Addr(d, n_cells), nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blk, self.norm, self.out = block(d, heads, dropout), nn.LayerNorm(d), nn.Linear(d, n_out)

    def forward(self, X, lay):
        h = torch.cat([self.q.expand(X.shape[0], -1, -1), X + self.addr(lay)], 1)
        return self.out(self.norm(self.blk(h)[:, 0]))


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
        self.register_buffer("patch", torch.randn(48, a.d, generator=g) / math.sqrt(48) * 2)   # fixed patch projection
        self.task = a.task
        self.experts = Experts(a.d, a.heads, a.n_exp, a.n_cells, a.dropout)
        self.bits = a.K if a.answer == "bits" else 0
        self.out = OutHead(a.d, a.heads, a.n_cells, a.dropout, 1 + a.K if self.bits else 10)
        self.wm = WorldModel(a)
        self.n_act = a.n_exp * a.n_cells + 1
        self.actor, self.critic = Reader(a.d, a.heads, self.n_act), Reader(a.d, a.heads, 1)


def embed(S, x):
    """The task's input as tokens of cell 0: text tokens (fixed embedding) or image patches (fixed projection)."""
    return x @ S.patch if x.dtype.is_floating_point else S.tok[x]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------------------------- real episodes
@torch.no_grad()
def collect(S, a, x, y, greedy=False, skip_prob=0.0):
    """B real episodes. X: (B, t_max + 1, N, d) the cells before every step (padded after the end); pe / pc / pm:
    (B, t_max - 1) the expert / cell / presence of each step's write; t_sub: the step of 'submit'."""
    B, dev = x.shape[0], x.device
    lay = Layout(x.shape[1], a.n_cells, a.l_cell, dev)
    T, T1, na = a.t_max, a.t_max - 1, S.n_act
    X = torch.cat([embed(S, x), torch.zeros(B, lay.n - lay.l_in, a.d, device=dev)], 1)
    Xs = [X]
    pe = torch.full((B, T1), -1, dtype=torch.long, device=dev)
    pc, pm = pe.clone(), torch.zeros(B, T1, dtype=torch.bool, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    t_sub = torch.full((B,), T - 1, dtype=torch.long, device=dev)
    ans = torch.zeros((B, y.shape[1]) if S.bits else (B,), dtype=torch.long, device=dev)
    R, exact = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
    for t in range(T):
        z = S.wm.encode(X, lay)
        logits = S.actor(z, S.wm.path_tokens(pe, pc), pm)
        if t == T - 1:
            logits[:, :-1] = -1e9
        act = logits.argmax(-1) if greedy else torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
        sub = (act == na - 1) & ~done
        wr = (act < na - 1) & ~done
        if sub.any():
            lo = S.out(X[sub], lay)
            if S.bits:                                      # soft reward from the answer bits, no sampling
                ans[sub] = (lo > 0).long()
                R[sub], exact[sub] = soft_reward(lo, y[sub]), exact_bits(lo, y[sub])
            else:
                ans[sub] = lo.argmax(-1) if greedy else torch.multinomial(F.softmax(lo, -1), 1).squeeze(1)
                R[sub] = exact[sub] = (ans[sub] == y[sub]).float()
            t_sub[sub] = t
        done = done | sub
        if t < T1:
            if skip_prob > 0:                                   # a real step left out on purpose (default: never)
                wr = wr & (torch.rand(B, device=dev) >= skip_prob)
            e, c = act // a.n_cells, act % a.n_cells
            pe[:, t] = torch.where(wr, e, pe[:, t])
            pc[:, t] = torch.where(wr, c, pc[:, t])
            pm[:, t] = wr
            X = S.experts.write(X, torch.where(wr, e, -1), torch.where(wr, c, -1), lay)
        Xs.append(X)
        if bool(done.all()):
            break
    Xs += [X] * (T + 1 - len(Xs))
    return {"X": torch.stack(Xs, 1), "pe": pe, "pc": pc, "pm": pm, "t_sub": t_sub, "ans": ans,
            "R": R, "exact": exact, "y": y, "lay": lay}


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
        X = S.experts.write(X, torch.where(kp[:, t], pe[:, t], -1), torch.where(kp[:, t], pc[:, t], -1), lay)
    if S.bits:
        return soft_reward(S.out(X, lay), ep["y"][rep]).view(B, M, P1)
    p_right = F.softmax(S.out(X, lay), -1).gather(1, ep["y"][rep][:, None]).squeeze(1)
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
        acc = ((S.wm.outcome(z[sub], ptv[sub], pmv[sub]).squeeze(-1) > 0) == (ep["R"][bi[sub]] > 0.5)).float().mean()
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
    Xn = S.experts.write(ep["X"][bi, ti], ep["pe"][bi, ti], ep["pc"][bi, ti], lay)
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


def out_step(S, a, ep, opt):
    """Output head: policy gradient on the real reward of --out_G answers sampled at the submit state (baseline = their
    mean; with out_G = 1 the outcome head's P(right)), plus an entropy bonus --out_ent."""
    B = ep["R"].shape[0]
    ar = torch.arange(B, device=ep["R"].device)
    lay, t_sub = ep["lay"], ep["t_sub"]
    Xs = ep["X"][ar, t_sub]
    if S.bits:                    # maximise the soft reward = minimise the masked BCE of the answer bits (its log)
        lo, y = S.out(Xs, lay), ep["y"]
        m = (y >= 0).float()
        loss = ((F.binary_cross_entropy_with_logits(lo, y.clamp_min(0), reduction="none") * m).sum(-1)
                / m.sum(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(S.out.parameters(), 1.0)
        opt.step()
        return {"out_bce": round(float(loss.detach()), 4)}
    lp = F.log_softmax(S.out(Xs, lay), -1)
    if a.out_G > 1:
        ans = torch.multinomial(lp.exp().detach(), a.out_G, replacement=True)            # (B, G)
        r = (ans == ep["y"][:, None]).float()
        adv = r - r.mean(1, keepdim=True)
        logp = lp.gather(1, ans)
    else:
        with torch.no_grad():
            z = S.wm.encode(Xs, lay)
            base = torch.sigmoid(S.wm.outcome(z, S.wm.path_tokens(ep["pe"], ep["pc"]),
                                              slot_mask(ep["pm"], t_sub)).squeeze(-1))
        adv, logp = (ep["R"] - base)[:, None], lp.gather(1, ep["ans"][:, None])
    ent = -(lp.exp() * lp).sum(-1).mean()
    loss = -(adv * logp).mean() - a.out_ent * ent
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(S.out.parameters(), 1.0)
    opt.step()
    return {"out_entropy": round(float(ent.detach()), 3)}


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
            logits = S.actor(z, ptok, pm)
            forced = step >= T - 1
            logits[forced, :-1] = -1e9
            act = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
            sub = (act == na - 1) & alive
            wr = (act < na - 1) & alive
            r = torch.zeros(len(bi), device=z.device)
            if a.credit == "terminal" and sub.any():
                r[sub] = torch.sigmoid(S.wm.outcome(z[sub], ptok[sub], pm[sub]).squeeze(-1))
            traj.append({"z": z, "pe": pe.clone(), "pc": pc.clone(), "pm": pm.clone(), "act": act,
                         "alive": alive.clone(), "forced": forced, "sub": sub})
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
    logits = logits.masked_fill(forced[..., None] & (torch.arange(na, device=z.device) < na - 1), -1e9)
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
    return {"critic_loss": round(float(l_c), 5), "imag_return": round(float(tg[0].mean()), 4),
            "actor_entropy": round(float((free * ent).sum() / free.sum().clamp_min(1)), 3)}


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


@torch.no_grad()
def evaluate(S, a, tests):
    S.eval()
    res = {}
    for n, (x, y) in tests.items():
        right, soft, writes, subs0 = 0.0, 0.0, 0.0, 0.0
        for i in range(0, len(x), a.eval_batch):
            ep = collect(S, a, x[i:i + a.eval_batch], y[i:i + a.eval_batch], greedy=True)
            right += float(ep["exact"].sum())
            soft += float(ep["R"].sum())
            writes += float(ep["pm"].sum())
            subs0 += float((ep["t_sub"] == 0).sum())
        res[n] = {"acc": round(right / len(x), 4), "soft": round(soft / len(x), 4), "writes": round(writes / len(x), 2),
                  "submit_at_0": round(subs0 / len(x), 3)}
    S.train()
    return res


@torch.no_grad()
def show_trajectories(S, a, tests, train_ep, n=3):
    """Print a few greedy test trajectories (expert->cell per step, the answer) and, with Shapley, the credits of the
    steps of one training episode: logs are the only record a gate job leaves."""
    S.eval()
    for key in list(tests)[:: max(1, len(tests) // 3)][:3]:
        x, y = tests[key][0][:n], tests[key][1][:n]
        ep = collect(S, a, x, y, greedy=True)
        for i in range(len(y)):
            steps = [f"e{int(ep['pe'][i, t])}>c{int(ep['pc'][i, t])}" for t in range(ep["pm"].shape[1]) if ep["pm"][i, t]]
            print(f"  traj size={key} #{i}: {' '.join(steps) or '-'} | submit at {int(ep['t_sub'][i])} answer "
                  f"{from_bits(ep['ans'][i]) if S.bits else int(ep['ans'][i])} truth "
                  f"{from_bits(y[i]) if S.bits else int(y[i])}", flush=True)
    S.train()
    if "credit" in train_ep and bool(train_ep["credit_mask"][0]):
        pm, cr = train_ep["pm"][0], train_ep["credit"][0]
        steps = [f"e{int(train_ep['pe'][0, t])}>c{int(train_ep['pc'][0, t])}:{float(cr[t]):+.3f}"
                 for t in range(pm.shape[0]) if pm[t]]
        print(f"  credits (train episode, R={float(train_ep['R'][0]):.2f}): {' '.join(steps)}", flush=True)


def run_cells(a, dev, rng, tests):
    S = System(a).to(dev)
    opt_w = torch.optim.AdamW(S.wm.parameters(), lr=a.lr, weight_decay=a.wd)
    opt_e = torch.optim.AdamW(S.experts.parameters(), lr=a.lr, weight_decay=a.wd)
    opt_o = torch.optim.AdamW(S.out.parameters(), lr=a.lr, weight_decay=a.wd)
    opt_a = torch.optim.AdamW(S.actor.parameters(), lr=a.lr, weight_decay=a.wd)
    opt_c = torch.optim.AdamW(S.critic.parameters(), lr=a.lr, weight_decay=a.wd)
    opts = (opt_w, opt_e, opt_o, opt_a, opt_c)
    sizes = {"experts": n_params(S.experts), "out_head": n_params(S.out), "world_model": n_params(S.wm),
             "actor": n_params(S.actor), "critic": n_params(S.critic)}
    replay, curve, diag = [], [], {}
    t0, tick, solved = time.time(), {}, 0.0
    cur, cur_succ, cur_since = (max(a.cur_start, a.ops_min) if a.curriculum else a.ops_max), 0.0, 0
    streak = 0
    for u in range(1, a.updates + 1):
        for o in opts:                                    # linear warmup
            for g in o.param_groups:
                g["lr"] = a.lr * min(1.0, u / max(1, a.warmup))
        k_ops = rng.randint(a.ops_min, cur)
        x, y = a.sampler(a.batch, k_ops, rng)
        c0 = time.time()
        ep = collect(S, a, x, y, skip_prob=a.skip_prob)
        if a.curriculum and a.cur_rule == "ema" and k_ops == cur:     # old rule: EMA success at the ceiling
            cur_succ, cur_since = 0.9 * cur_succ + 0.1 * float(ep["R"].mean()), cur_since + 1
            if cur_succ > a.cur_thresh and cur_since >= 20 and cur < a.ops_max:
                cur, cur_succ, cur_since = cur + 1, 0.0, 0
        if a.curriculum and a.cur_rule == "exact" and u % a.cur_every == 0 and cur < a.ops_max:
            # the author's rule: greedy accuracy >= cur_acc on every size up to the ceiling (and, arithmetic, all 300
            # one-operation expressions right), cur_patience checks in a row
            res = evaluate(S, a, {n: a.cur_sets[n] for n in range(a.ops_min, cur + 1)})
            ok = all(r["acc"] >= a.cur_acc for r in res.values())
            if a.task == "arith":
                diag["table"] = round(evaluate(S, a, {0: a.table})[0]["acc"] * len(a.table[1]))
                ok = ok and diag["table"] == len(a.table[1])
            streak = streak + 1 if ok else 0
            if streak >= a.cur_patience:
                cur, streak = cur + 1, 0
        diag["ops_ceiling"] = cur
        tick["collect"] = tick.get("collect", 0) + time.time() - c0
        solved = 0.99 * solved + 0.01 * float(ep["R"].mean())
        if a.credit == "shapley":
            c0 = time.time()
            ep["credit"], cd = shapley_credits(S, a, ep)
            diag.update(cd)
            tick["shapley"] = tick.get("shapley", 0) + time.time() - c0
        replay = (replay + [ep])[-a.replay:]
        c0 = time.time()
        diag.update(wm_step(S, a, ep, opt_w))
        if len(replay) > 1:
            wm_step(S, a, replay[rng.randrange(len(replay) - 1)], opt_w)
        tick["world_model"] = tick.get("world_model", 0) + time.time() - c0
        c0 = time.time()
        diag.update(expert_step(S, a, ep, opt_e))
        diag.update(out_step(S, a, ep, opt_o))
        tick["experts_out"] = tick.get("experts_out", 0) + time.time() - c0
        c0 = time.time()
        diag.update(imagine_step(S, a, ep, opt_a, opt_c))
        tick["imagination"] = tick.get("imagination", 0) + time.time() - c0
        if u % a.every == 0 or u == a.updates:
            diag.update(worth_check(S, a, ep))
            used = torch.bincount(ep["pe"][ep["pm"]], minlength=a.n_exp).float()
            p = used / used.sum().clamp_min(1)
            diag["expert_use_entropy"] = round(float(-(p[p > 0] * p[p > 0].log()).sum()), 3)
            diag["train_writes"] = round(float(ep["pm"].sum(1).float().mean()), 2)
            curve.append((u, evaluate(S, a, tests)))
            show_trajectories(S, a, tests, ep)
            print(time.strftime("%H:%M:%S"), f"update {u}/{a.updates} solved(train) {solved:.3f} test "
                  f"{ {n: r['acc'] for n, r in curve[-1][1].items()} } {diag} "
                  f"time {({k: round(v) for k, v in tick.items()})} ({time.time() - t0:.0f}s)", flush=True)
    return {"params": sizes, "final": curve[-1][1], "curve": curve, "diag": diag}


# ---------------------------------------------------------------------------------------------- baselines
class TF(nn.Module):
    """A plain transformer reading the expression -> the digit (the comparison arm)."""

    def __init__(self, d, heads, layers):
        super().__init__()
        self.emb, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(64, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList(block(d, heads) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, 10)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), h], 1)
        for b in self.blocks:
            h = b(h)
        return self.out(self.norm(h[:, 0]))


def run_tf(a, dev, rng, tests):
    m = TF(a.d, a.heads, a.tf_layers).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    curve, t0, solved = [], time.time(), 0.0
    for u in range(1, a.updates + 1):
        x, y = tasks(a.batch, rng.randint(a.ops_min, a.ops_max), rng, dev, mod=10)
        if a.arm == "tf_sup":
            lo = m(x)
            loss = F.cross_entropy(lo, y)
            solved = 0.99 * solved + 0.01 * float((lo.argmax(-1) == y).float().mean())
        else:
            xg, yg = x.repeat_interleave(a.G, 0), y.repeat_interleave(a.G, 0)
            lp = F.log_softmax(m(xg), -1)
            ans = torch.multinomial(lp.exp(), 1).squeeze(1)
            r = (ans == yg).float()
            adv = r - r.view(-1, a.G).mean(1).repeat_interleave(a.G)
            ent = -(lp.exp() * lp).sum(-1).mean()
            loss = -(adv * lp.gather(1, ans[:, None]).squeeze(1)).mean() - a.ent * ent
            solved = 0.99 * solved + 0.01 * float(r.mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if u % a.every == 0 or u == a.updates:
            m.eval()
            with torch.no_grad():
                res = {n: {"acc": round(float((m(xt).argmax(-1) == yt).float().mean()), 4)}
                       for n, (xt, yt) in tests.items()}
            m.train()
            curve.append((u, res))
            print(time.strftime("%H:%M:%S"), f"update {u}/{a.updates} solved(train) {solved:.3f} test "
                  f"{ {n: r['acc'] for n, r in res.items()} } ({time.time() - t0:.0f}s)", flush=True)
    return {"params": {"transformer": n_params(m)}, "final": curve[-1][1], "curve": curve}


def main(a):
    BLOCK.update(norm_first=a.ln == "pre", activation=a.act)
    if a.arm != "cells":
        a.answer = "digit"                                # the transformer arms say one digit (mod 10)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(a.device)
    trng = random.Random(12345)
    if a.task == "arith":
        a.K = n_bits(max(a.ops_max, *a.test_ops)) if a.answer == "bits" else 0
        md = 0 if a.answer == "bits" else 10
        a.sampler = lambda B, k, r: tasks(B, k, r, dev, md, a.K)
        tests = {n: tasks(a.n_test, n, trng, dev, md, a.K) for n in a.test_ops}
        crng = random.Random(54321)
        a.cur_sets = {n: tasks(a.cur_n, n, crng, dev, md, a.K) for n in range(a.ops_min, a.ops_max + 1)}
        a.table = one_op_table(dev, a.K)
    elif a.task == "sat":
        a.answer = "digit"
        a.sampler = lambda B, k, r: sat_tasks(B, k, r, dev, a.sat_balance)
        tests = {n: sat_tasks(a.n_test, n, trng, dev, a.sat_balance) for n in a.test_ops}
        crng = random.Random(54321)
        a.cur_sets = {n: sat_tasks(a.cur_n, n, crng, dev, a.sat_balance) for n in range(a.ops_min, a.ops_max + 1)}
    else:
        a.answer = "digit"
        data = Cifar(a.data, dev)
        a.sampler = lambda B, k, r: data.sample(B, r)
        tests = {"test": data.sample(a.n_test, trng, test=True)}
        a.curriculum = 0
    t0 = time.time()
    res = run_cells(a, dev, rng, tests) if a.arm == "cells" else run_tf(a, dev, rng, tests)
    a.sampler = a.cur_sets = a.table = None
    res.update({"config": {k: v for k, v in vars(a).items() if k not in ("sampler", "cur_sets", "table")}, "seconds": round(time.time() - t0, 1),
                "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else None})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="cells", choices=["cells", "tf_rl", "tf_sup"])
    ap.add_argument("--task", default="arith", choices=["arith", "sat", "cifar"],
                    help="arith: expressions (size = operations); sat: 3-SAT, satisfiable or not (size = variables, "
                         "3..10); cifar: CIFAR-10 as 64 patch tokens (no curriculum)")
    ap.add_argument("--data", default="", help="cifar: folder of the binary CIFAR-10 files")
    ap.add_argument("--credit", default="terminal", choices=["terminal", "shapley"])
    ap.add_argument("--M", type=int, default=8, help="shapley: random orders per episode")
    ap.add_argument("--seg", type=int, default=1, help="shapley: written steps per player")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--ln", default="post", choices=["post", "pre"], help="LayerNorm placement in all blocks")
    ap.add_argument("--act", default="gelu", choices=["gelu", "relu"])
    ap.add_argument("--dropout", type=float, default=0.1, help="experts and output head only")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--sat_balance", type=int, default=1)
    ap.add_argument("--answer", default="bits", choices=["bits", "digit"],
                    help="arith: bits = the exact integer as sign + magnitude bits, soft reward exp(-BCE); digit = mod 10")
    ap.add_argument("--cur_rule", default="exact", choices=["exact", "ema"])
    ap.add_argument("--cur_every", type=int, default=250, help="exact: updates between checks")
    ap.add_argument("--cur_acc", type=float, default=0.99)
    ap.add_argument("--cur_patience", type=int, default=2)
    ap.add_argument("--cur_n", type=int, default=300, help="exact: expressions per size in a check")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n_exp", type=int, default=8)
    ap.add_argument("--n_cells", type=int, default=16)
    ap.add_argument("--l_cell", type=int, default=8, help="tokens of an empty cell")
    ap.add_argument("--k_lat", type=int, default=100, help="latent tokens of the world model")
    ap.add_argument("--enc_blocks", type=int, default=4)
    ap.add_argument("--dec_blocks", type=int, default=4)
    ap.add_argument("--tr_blocks", type=int, default=6)
    ap.add_argument("--wm_states", type=int, default=256, help="real states per world-model / expert update")
    ap.add_argument("--starts", type=int, default=256, help="real states imagination starts from")
    ap.add_argument("--shap_eps", type=int, default=16, help="episodes per update that get Shapley credits")
    ap.add_argument("--curriculum", type=int, default=1)
    ap.add_argument("--cur_start", type=int, default=1)
    ap.add_argument("--cur_thresh", type=float, default=0.6)
    ap.add_argument("--t_max", type=int, default=50, help="steps per episode, the last one is 'submit'")
    ap.add_argument("--ops_min", type=int, default=1)
    ap.add_argument("--ops_max", type=int, default=20)
    ap.add_argument("--test_ops", type=lambda s: [int(v) for v in s.split(",")], default=[1, 2, 3, 5, 8, 12, 16, 20])
    ap.add_argument("--updates", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval_batch", type=int, default=250)
    ap.add_argument("--H", type=int, default=8, help="imagination horizon")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out_G", type=int, default=4, help="answers sampled at the submit state for the output head")
    ap.add_argument("--out_ent", type=float, default=0.1, help="entropy bonus of the output head")
    ap.add_argument("--replay", type=int, default=4, help="recent batches the world model also trains on")
    ap.add_argument("--skip_prob", type=float, default=0.0, help="real steps left out on purpose")
    ap.add_argument("--chunk", type=int, default=1024, help="rows per call of the transition in Shapley rollouts")
    ap.add_argument("--tf_layers", type=int, default=4)
    ap.add_argument("--G", type=int, default=4, help="tf_rl: answers per task")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    print("@@RESULT " + json.dumps(main(ap.parse_args())), flush=True)
