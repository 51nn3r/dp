"""World-model study on the cells task (2026-12-05): train world models OFFLINE on a fixed set of episodes and
measure what imagination and Shapley worth need, without running Dreamer.

Data (one job, no files): the cells task with frozen pretrained experts (dreamerv3.CellsEnv); episodes from a mix of
behaviour policies (random writes with a random stopping chance, the fixed routing, submit at once). Episodes are kept
as (expression, actions); observations are rebuilt by replaying the frozen experts (deterministic, cheap).
Measures on held-out episodes:
  rec        relative reconstruction error of the observation from the posterior
  rew_post   reward at 'submit' predicted from the posterior state: accuracy, Brier
  rew_open   the same from an open-loop rollout of the prior from the first observation with the real actions
             (what imagination and the latent worth of a coalition rely on)
  cf_*       counterfactual episodes (a random subset of writes skipped, as a Shapley coalition): open-loop prediction
             vs the real reward of the modified episode: accuracy, Brier, correlation
World models (--wm): v3 (the DreamerV3 RSSM of dreamerv3.py, MLP encoder of the flattened cells); cells (the author's:
encoder of 4 attention blocks over the cell tokens + 100 latent tokens, path, attention transition, deterministic;
--recon full | partial: the decoder also gets a noisy copy of the cells; --trip: triplet loss on the [k, depth] latent,
same / different digit of the output head); verifier (reference: 4 blocks over the cells at 'submit' -> P(right)).
  python3 wm_study.py --wm v3 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from dreamerv3 import CellsEnv, TwoHot, WorldModel, kl, symlog


class CellsWM(torch.nn.Module):
    """The author's world model: encoder [all cell tokens] + [k latent tokens] -> enc_blocks -> the k tokens (z, shape
    [k, depth]); path = one token per write (expert, cell, step); transition [z] + [path] + [action] -> blocks ->
    next z (deterministic); decoder [template per cell token (+ a noisy copy of the cells for partial
    reconstruction)] + [z] -> blocks -> cells; outcome head: P(right) if 'submit' now."""

    def __init__(self, a, env):
        super().__init__()
        from cell_dreamer import Addr, Reader, block
        d, self.k = a.cd, a.k_lat
        self.addr = Addr(d, a.n_cells)
        self.lat = torch.nn.Parameter(torch.randn(1, a.k_lat, d) * 0.02)
        self.tmpl = torch.nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.enc = torch.nn.ModuleList(block(d, 4) for _ in range(a.enc_blocks))
        self.dec = torch.nn.ModuleList(block(d, 4) for _ in range(a.dec_blocks))
        self.tr = torch.nn.ModuleList(block(d, 4) for _ in range(a.tr_blocks))
        self.e_exp, self.e_cell = torch.nn.Embedding(a.n_exp, d), torch.nn.Embedding(a.n_cells, d)
        self.e_step = torch.nn.Embedding(a.t_max, d)
        self.act_mark = torch.nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.znorm, self.tnorm, self.dec_out = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d), torch.nn.Linear(d, d)
        self.outcome = Reader(d, 4, 1)
        self.lay = env.lay

    def encode(self, X):
        h = torch.cat([X + self.addr(self.lay), self.lat.expand(X.shape[0], -1, -1)], 1)
        for b in self.enc:
            h = b(h)
        return self.znorm(h[:, -self.k:])

    def decode(self, z, hint=None):
        t = (self.tmpl + self.addr(self.lay)).expand(z.shape[0], -1, -1)
        if hint is not None:
            t = t + hint
        h = torch.cat([t, z], 1)
        for b in self.dec:
            h = b(h)
        return self.dec_out(h[:, :self.lay.n])

    def path_tokens(self, pe, pc):
        steps = torch.arange(pe.shape[1], device=pe.device)
        return self.e_exp(pe.clamp_min(0)) + self.e_cell(pc.clamp_min(0)) + self.e_step(steps)[None]

    def step(self, z, ptok, pmask, exp, cell, t):
        B = z.shape[0]
        act = (self.e_exp(exp) + self.e_cell(cell) + self.e_step(t))[:, None] + self.act_mark
        h = torch.cat([z, ptok, act], 1)
        no = torch.zeros(B, self.k, dtype=torch.bool, device=z.device)
        pad = torch.cat([no, ~pmask, no[:, :1]], 1)
        for b in self.tr:
            h = b(h, src_key_padding_mask=pad)
        return self.tnorm(h[:, :self.k])


class Verifier(torch.nn.Module):
    """Upper reference: a transformer over the cells at 'submit' -> P(the head's answer is right)."""

    def __init__(self, a, env):
        super().__init__()
        from cell_dreamer import Addr, block
        d = a.cd
        self.addr, self.lay = Addr(d, a.n_cells), env.lay
        self.q = torch.nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = torch.nn.ModuleList(block(d, 4) for _ in range(a.enc_blocks))
        self.norm, self.out = torch.nn.LayerNorm(d), torch.nn.Linear(d, 1)

    def forward(self, X):
        h = torch.cat([self.q.expand(X.shape[0], -1, -1), X + self.addr(self.lay)], 1)
        for b in self.blocks:
            h = b(h)
        return self.out(self.norm(h[:, 0])).squeeze(-1)


def triplet(z, label, margin):
    """Triplet loss on [k, depth] latents: same label closer than a different label by margin (mean squared distance)."""
    n = len(z)
    if n < 3:
        return z.new_zeros(())
    zf = z.flatten(1)
    same = label[:, None] == label[None]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos_ok, neg_ok = same & ~eye, ~same
    rows = pos_ok.any(1) & neg_ok.any(1)
    if not rows.any():
        return z.new_zeros(())
    pos = torch.multinomial(pos_ok[rows].float(), 1).squeeze(1)
    neg = torch.multinomial(neg_ok[rows].float(), 1).squeeze(1)
    za = zf[rows]
    dp = ((za - zf[pos]) ** 2).mean(1)
    dn = ((za - zf[neg]) ** 2).mean(1)
    return F.relu(dp - dn + margin).mean()


def run(a):
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    env = CellsEnv(1, dev, a)
    print("reference (frozen experts):", {k: round(v, 3) for k, v in env.ref.items()}, flush=True)
    T1 = a.t_max - 1                                  # writes at most, then submit
    na = env.n_act
    rng = random.Random(a.seed + 1)

    def episodes(n):
        """n episodes: expressions (n, l_in), answers, actions (n, T1 + 1): writes then 'submit' (index na - 1)."""
        x, y = zip(*[env.batch(1) for _ in range(n)])
        x, y = torch.cat(x), torch.cat(y)
        acts = torch.full((n, T1 + 1), na - 1, dtype=torch.long, device=dev)
        kind = torch.randint(0, 10, (n,), device=dev)
        for i in range(n):
            if kind[i] < 6:                               # random writes, random stop
                p = rng.uniform(0.05, 0.5)
                k = 0
                while k < T1 and rng.random() > p:
                    acts[i, k] = rng.randrange(na - 1)
                    k += 1
            elif kind[i] < 9:                             # the fixed routing, maybe cut short
                k = rng.randint(1, min(a.pre_steps, T1))
                for t in range(k):
                    acts[i, t] = (t % a.n_exp) * a.n_cells + 1 + t % (a.n_cells - 1)
        return x, y, acts

    @torch.no_grad()
    def replay(x, y, acts):
        """Observations (n, L, D) with L = T1 + 2, previous actions, rewards, continue flags, mask."""
        n, L = len(x), T1 + 2
        X = env.contents(x)
        obs = [X.flatten(1)] if a.wm == "v3" else [X]
        prev = [torch.zeros(n, dtype=torch.long, device=dev)]
        rew, cont = [torch.zeros(n, device=dev)], [torch.ones(n, device=dev)]
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        mask = [alive.clone()]
        for t in range(T1 + 1):
            a_t = acts[:, t]
            sub = alive & (a_t == na - 1)
            wr = alive & ~sub
            r = torch.zeros(n, device=dev)
            if sub.any():
                r[sub] = (env.head(X[sub], env.lay).argmax(-1) == y[sub]).float()
            e, c = a_t // a.n_cells, a_t % a.n_cells
            X = env.experts.write(X, torch.where(wr, e, -1), torch.where(wr, c, -1), env.lay)
            obs.append(X.flatten(1) if a.wm == "v3" else X)
            prev.append(a_t)
            rew.append(r)
            cont.append(torch.where(sub, torch.zeros_like(r), torch.ones_like(r)))
            mask.append(alive.clone())
            alive = alive & ~sub
        st = lambda v: torch.stack(v, 1)
        return st(obs)[:, :L], st(prev)[:, :L], st(rew)[:, :L], st(cont)[:, :L], st(mask)[:, :L]

    x_tr, y_tr, a_tr = episodes(a.n_train)
    x_te, y_te, a_te = episodes(a.n_eval)
    rew_rate = float(replay(x_te, y_te, a_te)[2].sum(1).mean())
    print(f"data: {a.n_train} train / {a.n_eval} eval episodes, success rate of the behaviour {rew_rate:.3f}", flush=True)

    if a.wm == "v3":
        wm = WorldModel(a, env.obs_dim, na).to(dev)
    elif a.wm == "verifier":
        wm = Verifier(a, env).to(dev)
    else:
        wm = CellsWM(a, env).to(dev)
    two = TwoHot(dev)
    opt = torch.optim.Adam(wm.parameters(), lr=a.lr, eps=1e-8)

    def wm_loss(obs, prev, rew, cont, mask):
        first = torch.zeros_like(mask)
        first[:, 0] = True
        hs, zs, posts, priors = wm.observe(obs, prev, first)
        f = torch.cat([hs, zs], -1)
        m = mask.float()
        l_dec = ((wm.dec(f) - symlog(obs)) ** 2).sum(-1)
        l_rew = two.loss(wm.rew(f), rew)
        l_cont = F.binary_cross_entropy_with_logits(wm.cont(f).squeeze(-1), cont, reduction="none")
        l_dyn, l_rep = kl(posts.detach(), priors).clamp(min=1.0), kl(posts, priors.detach()).clamp(min=1.0)
        tot = ((l_dec + l_rew + l_cont + 0.5 * l_dyn + 0.1 * l_rep) * m).sum() / m.sum()
        return tot, f

    def path_of(prev, upto):
        """Expert / cell ids of the writes among the first `upto` actions (prev[:, 1:]), presence mask."""
        acts = prev[:, 1:]
        wr = acts != na - 1
        pe, pc = torch.where(wr, acts // a.n_cells, -1), torch.where(wr, acts % a.n_cells, -1)
        pm = wr & (torch.arange(acts.shape[1], device=dev)[None] < upto[:, None])
        return pe, pc, pm

    def cells_loss(obs, prev, rew, cont, mask):
        """Per state: encode; transition to the next state; reconstruction; outcome at 'submit'; triplet."""
        B, L = obs.shape[:2]
        last = (cont == 0) & mask                           # entries reached by 'submit'
        k_sub = last.float().argmax(1)                      # index of the terminal entry
        valid = torch.arange(L, device=dev)[None] < k_sub[:, None]          # states before 'submit'
        bi, ti = valid.nonzero(as_tuple=True)
        X = obs[bi, ti]
        z = wm.encode(X)
        hint = None
        if a.recon == "partial":
            sd = X.std(dim=(1, 2), keepdim=True)
            hint = X + torch.randn_like(X) * sd * torch.empty(len(X), 1, 1, device=dev).uniform_(0.5, 2.0)
        l_rec = ((wm.decode(z, hint) - X) ** 2).mean() / (X.pow(2).mean() + 1e-6)
        pe, pc, _ = path_of(prev, torch.zeros(B, dtype=torch.long, device=dev))
        ptok = wm.path_tokens(pe[bi], pc[bi])
        pm = path_of(prev, ti)[2] if False else (pe[bi] >= 0) & (torch.arange(pe.shape[1], device=dev)[None] < ti[:, None])
        idx = torch.full((B, L), -1, dtype=torch.long, device=dev)
        idx[bi, ti] = torch.arange(len(bi), device=dev)
        a_next = prev[bi, ti + 1]
        wr = a_next != na - 1
        l_tr = z.new_zeros(())
        if wr.any():
            nxt_X = obs[bi[wr], ti[wr] + 1]
            with torch.no_grad():
                z_next = wm.encode(nxt_X)
            zp = wm.step(z[wr], ptok[wr], pm[wr], a_next[wr] // a.n_cells, a_next[wr] % a.n_cells, ti[wr])
            l_tr = ((zp - z_next) ** 2).mean()
        sub = ~wr
        r_sub = rew[bi[sub], ti[sub] + 1]
        l_out = F.binary_cross_entropy_with_logits(wm.outcome(z[sub], ptok[sub], pm[sub]).squeeze(-1), r_sub)
        l_tri = z.new_zeros(())
        if a.trip > 0 and sub.sum() > 2:
            with torch.no_grad():
                lab = env.head(X[sub], env.lay).argmax(-1) if a.trip_label == "answer" else r_sub.long()
            l_tri = triplet(z[sub], lab, a.margin)
        tot = l_rec + l_tr + l_out + a.trip * l_tri
        return tot, {"rec": float(l_rec.detach()), "trans": float(l_tr.detach()), "out": float(l_out.detach()), "tri": float(l_tri.detach())}

    def verifier_loss(obs, prev, rew, cont, mask):
        last = (cont == 0) & mask
        bi, ti = last.nonzero(as_tuple=True)
        X = obs[bi, ti - 1]                               # the cells when 'submit' was chosen
        return F.binary_cross_entropy_with_logits(wm(X), rew[bi, ti]), {}

    @torch.no_grad()
    def open_loop(obs0, acts):
        """Prior rollout from the first observation with the given actions; predicted reward at 'submit'."""
        n = len(obs0)
        pred = torch.zeros(n, device=dev)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        if a.wm != "v3":
            z = wm.encode(obs0)
            pe = torch.full((n, T1 + 1), -1, dtype=torch.long, device=dev)
            pc, pm = pe.clone(), torch.zeros(n, T1 + 1, dtype=torch.bool, device=dev)
            for t in range(T1 + 1):
                sub = alive & (acts[:, t] == na - 1)
                if sub.any():
                    pred[sub] = torch.sigmoid(wm.outcome(z[sub], wm.path_tokens(pe[sub], pc[sub]), pm[sub]).squeeze(-1))
                alive = alive & ~sub
                if not alive.any():
                    break
                rows = alive.nonzero().squeeze(1)
                e, c = acts[rows, t] // a.n_cells, acts[rows, t] % a.n_cells
                z[rows] = wm.step(z[rows], wm.path_tokens(pe[rows], pc[rows]), pm[rows], e, c,
                                  torch.full_like(e, t))
                pe[rows, t], pc[rows, t], pm[rows, t] = e, c, True
            return pred
        h = torch.zeros(n, a.deter, device=dev)
        z = torch.zeros(n, a.groups * a.classes, device=dev)
        h = wm.gru(wm.inp(torch.cat([z, torch.zeros(n, na, device=dev)], -1)), h)
        z = wm.sample(wm.dist(wm.post(torch.cat([h, wm.enc(symlog(obs0))], -1))))
        for t in range(T1 + 1):
            h, z, _ = wm.img_step(h, z, acts[:, t])
            r = two.mean(wm.rew(torch.cat([h, z], -1)))
            sub = alive & (acts[:, t] == na - 1)
            pred = torch.where(sub, r, pred)
            alive = alive & ~sub
        return pred

    def stats(pred, real):
        acc = float(((pred > 0.5).float() == real).float().mean())
        brier = float(((pred.clamp(0, 1) - real) ** 2).mean())
        corr = float(torch.corrcoef(torch.stack([pred, real]))[0, 1]) if pred.std() > 0 and real.std() > 0 else float("nan")
        return round(acc, 3), round(brier, 4), round(corr, 3)

    @torch.no_grad()
    def evaluate():
        out, n = {}, a.n_eval
        obs, prev, rew, cont, mask = replay(x_te, y_te, a_te)
        last = (cont == 0) & mask
        bi, ti = last.nonzero(as_tuple=True)
        real = rew[bi, ti]
        if a.wm == "verifier":
            out["rew_post"] = stats(torch.sigmoid(wm(obs[bi, ti - 1])), real)
            return out
        if a.wm == "v3":
            _, f = wm_loss(obs, prev, rew, cont, mask)
            m = mask.float()
            rec = (((wm.dec(f) - symlog(obs)) ** 2).sum(-1) * m).sum() / ((symlog(obs) ** 2).sum(-1) * m).sum()
            out["rec"] = round(float(rec), 4)
            out["rew_post"] = stats(two.mean(wm.rew(f))[last], rew[last])
        else:
            X = obs[bi, ti - 1]
            z = wm.encode(X)
            out["rec"] = round(float(((wm.decode(z) - X) ** 2).mean() / X.pow(2).mean()), 4)
            pe, pc, _ = path_of(prev, torch.zeros(len(prev), dtype=torch.long, device=dev))
            pm = (pe[bi] >= 0) & (torch.arange(pe.shape[1], device=dev)[None] < (ti - 1)[:, None])
            out["rew_post"] = stats(torch.sigmoid(wm.outcome(z, wm.path_tokens(pe[bi], pc[bi]), pm).squeeze(-1)), real)
        out["rew_open"] = stats(open_loop(obs[:, 0], a_te), real)
        cf = a_te.clone()                                  # skip a random subset of the writes
        drop = (torch.rand(cf.shape, device=dev) < 0.5) & (cf != na - 1)
        kept = []
        for i in range(n):
            row = cf[i][~drop[i]]
            kept.append(torch.cat([row, torch.full((T1 + 1 - len(row),), na - 1, dtype=torch.long, device=dev)]))
        cf = torch.stack(kept)
        o2, _, r2, c2, m2 = replay(x_te, y_te, cf)
        out["cf_open"] = stats(open_loop(o2[:, 0], cf), r2[(c2 == 0) & m2])
        return out

    curve, t0 = [], time.time()
    for u in range(1, a.updates + 1):
        idx = torch.randint(0, a.n_train, (a.batch,), device=dev)
        obs, prev, rew, cont, mask = replay(x_tr[idx], y_tr[idx], a_tr[idx])
        lossf = wm_loss if a.wm == "v3" else verifier_loss if a.wm == "verifier" else cells_loss
        loss, parts = lossf(obs, prev, rew, cont, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1000.0)
        opt.step()
        if u % a.every == 0 or u == a.updates:
            res = evaluate()
            curve.append((u, res))
            if isinstance(parts, dict) and parts:
                res["train_parts"] = {k: round(v, 4) for k, v in parts.items()}
            print(time.strftime("%H:%M:%S"), f"update {u}/{a.updates} loss {float(loss):.3f} {res} "
                  f"(acc, brier, corr) ({time.time() - t0:.0f}s)", flush=True)
    return {"wm": a.wm, "reference": env.ref, "behaviour_success": rew_rate, "final": curve[-1][1], "curve": curve,
            "config": vars(a), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default="v3", choices=["v3", "cells", "verifier"])
    ap.add_argument("--k_lat", type=int, default=100)
    ap.add_argument("--enc_blocks", type=int, default=4)
    ap.add_argument("--dec_blocks", type=int, default=4)
    ap.add_argument("--tr_blocks", type=int, default=6)
    ap.add_argument("--recon", default="full", choices=["full", "partial"])
    ap.add_argument("--trip", type=float, default=0.0, help="weight of the triplet loss on the latent")
    ap.add_argument("--trip_label", default="answer", choices=["answer", "reward"])
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--updates", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--t_max", type=int, default=8)
    ap.add_argument("--n_exp", type=int, default=8)
    ap.add_argument("--n_cells", type=int, default=16)
    ap.add_argument("--l_cell", type=int, default=8)
    ap.add_argument("--cd", type=int, default=64)
    ap.add_argument("--ops_min", type=int, default=1)
    ap.add_argument("--ops_max", type=int, default=2)
    ap.add_argument("--pre_steps", type=int, default=4)
    ap.add_argument("--pre_updates", type=int, default=4000)
    ap.add_argument("--deter", type=int, default=256)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--classes", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    print("@@RESULT " + json.dumps(run(ap.parse_args())), flush=True)
