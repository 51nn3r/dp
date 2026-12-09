"""Experiment 24 (2026-12-03): Knights and Knaves from scratch: the Dreamer-trained looped cell system against
transformers trained by gradient descent.

Puzzle: N people with distinct names; each says one statement about two different people (themselves allowed):
IS a, NOT a, a AND b, a OR b, a IMP b, a IFF b, where an atom is "X is a knight" or "X is a knave". A knight's
statement is true, a knave's false. Only puzzles with exactly one consistent assignment are kept (all 2^N checked).
Text: 7 tokens per person: NAME SAYS OP POL NAME POL NAME (PAD PAD for one-atom statements). Every token is embedded
with its position inside its statement and the statement's id; ids and names are drawn at random per puzzle, so
nothing depends on how many statements there are.
Cells: [batch, tokens, depth], the embedded text. The system: ONE expert (a transformer block: attention + MLP,
residual) rewrites all cells K times; the readout says knight / knave from each speaker's NAME cell. Training draws K
per batch from 0..K_max (every rewrite is the last one for some batches; with K = 0 the embedding is the last expert).
Credit:
  bptt      gradient through all rewrites (the same system trained by gradient descent)
  dreamer   the readout (its own gradient) gives the wanted final cells: a step along its derivative of size beta
            times the speaker cells' size; the last rewrite learns towards its own output plus that change (the
            expert's own gradient; nothing flows between rewrites)
  dreamer --prop tp   the author's model with disputes: the wanted state is carried back to every earlier rewrite
            and to the embedding through the Dreamer's inverse of a rewrite (learned from forward runs only; the
            later change's size kept); every rewrite learns towards its own wanted output (its own gradient)
  dreamer --prop ltp  the same with the Dreamer's LOCAL inverse: given a rewrite's input x and a wanted change dy of
            its output, the input change that gives it; learned from forward runs with small random input changes
  dreamer --prop sens the same with the Dreamer's SENSITIVITY model G(x, v): how the output's component along v
            depends on each input component; learned from forward runs only (<G(x, v), dx> fits <v, f(x + dx) - f(x)>
            for random small dx); the dispute carries back G(x, wanted change); first --warm updates: root only
  dreamer --prop dream  the Dreamer with gradient hints: a learned model D(x, v, g) gives the change of a rewrite's
            input for a wanted change v of its output; it sees the rewrite's input x, v and a hint g = the derivative of
            this one rewrite applied to v (--hint 0: g = 0, as for a non-differentiable expert); nothing ties its
            answer to g: D learns that f(x + u) - f(x) should be v for its answer u, with a small u (--lam), through
            this one rewrite (finite steps, not the derivative's infinitesimal one); D is used in training only;
            --check c (my addition, forward runs only): a proposed input change is run through the rewrite and kept
            only if the output moves towards v (cosine > c), scaled by the best factor in [0, 1] (no overshoot);
            --dform mix: D's answer is per cell a weight >= 0 of the hint's direction plus a weight >= 0 of v;
            --shap M (my addition, forward runs only): the wanted changes of all outputs (embedding, every
            rewrite) are players (segments of --seg consecutive outputs); coalitions applied during a real forward
            run (output + its wanted change); Shapley value of each segment for the final loss from M random
            orders, per puzzle; a change is learned only where its value is > 0 (accept or dispute)
  dreamer --prop jac  diagnostic only: the same, with the direction back from the derivative through one rewrite
            (what a perfect inverse would give; it crosses the expert's boundary, so it is not the method)
  tf        reference: a standard transformer (untied layers) over the same embedded text, gradient descent
Train on N in [nmin, nmax]; test on N 2..8 (more people than in training too), the loop at K_max and more rewrites.
  python3 cells_kk.py --method dreamer --kmax 8
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, SAYS, IS, NOT, AND, OR, IMP, IFF, KNIGHT, KNAVE = range(10)
NAME0, N_NAMES, N_IDS, TOK = 10, 10, 16, 7
V = NAME0 + N_NAMES


def puzzles(B, N, gen):
    """B puzzles of N people with exactly one solution: tokens (B, 7N), statement ids (B, 7N), answers (B, N)."""
    A = 2 ** N
    X = ((torch.arange(A)[:, None] >> torch.arange(N)[None]) & 1).bool()       # (A, N): every assignment, 1 = knight
    toks, ans, have = [], [], 0
    while have < B:
        C = 4 * (B - have) + 64
        op = torch.randint(IS, IFF + 1, (C, N), generator=gen)
        ab = torch.rand(C, N, N, generator=gen).argsort(-1)[..., :2]            # two different people
        pol = torch.randint(0, 2, (C, N, 2), generator=gen).bool()             # True: "... is a knight"
        Xc = X[None].expand(C, A, N)
        va = torch.gather(Xc, 2, ab[..., 0][:, None, :].expand(C, A, N)) == pol[..., 0][:, None, :]
        vb = torch.gather(Xc, 2, ab[..., 1][:, None, :].expand(C, A, N)) == pol[..., 1][:, None, :]
        o = op[:, None, :]
        said = torch.where(o == IS, va, torch.where(o == NOT, ~va, torch.where(o == AND, va & vb, torch.where(
            o == OR, va | vb, torch.where(o == IMP, ~va | vb, va == vb)))))
        cons = (said == Xc).all(-1)                                            # (C, A): consistent assignments
        k = (cons.sum(-1) == 1).nonzero().squeeze(1)[: B - have]
        if len(k) == 0:
            continue
        sol = X[cons[k].float().argmax(-1)]
        nm = torch.rand(len(k), N_NAMES, generator=gen).argsort(-1)[:, :N] + NAME0
        a_nm, b_nm = torch.gather(nm, 1, ab[k][..., 0]), torch.gather(nm, 1, ab[k][..., 1])
        pa = torch.where(pol[k][..., 0], KNIGHT, KNAVE)
        pb = torch.where(pol[k][..., 1], KNIGHT, KNAVE)
        one = (op[k] == IS) | (op[k] == NOT)
        pb, b_nm = torch.where(one, PAD, pb), torch.where(one, PAD, b_nm)
        t = torch.stack([nm, torch.full_like(nm, SAYS), op[k], pa, a_nm, pb, b_nm], -1)
        toks.append(t.reshape(len(k), N * TOK))
        ans.append(sol.float())
        have += len(k)
    ids = torch.rand(B, N_IDS, generator=gen).argsort(-1)[:, :N].repeat_interleave(TOK, 1)
    return torch.cat(toks), ids, torch.cat(ans)


class Embed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.tok, self.pos, self.sid = nn.Embedding(V, d), nn.Embedding(TOK, d), nn.Embedding(N_IDS, d)

    def forward(self, tok, ids):
        pos = torch.arange(tok.shape[1], device=tok.device) % TOK
        return self.tok(tok) + self.pos(pos)[None] + self.sid(ids)


class Readout(nn.Module):
    """speaker: the answer about a person is read from their NAME cell; statement: from the mean of all cells of
    their statement (then every cell gets a wanted change from the readout, not only the NAME cells)."""

    def __init__(self, d, mode="speaker"):
        super().__init__()
        self.mode = mode
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, 1)

    def forward(self, h):
        if self.mode == "statement":
            B, T, d = h.shape
            return self.out(self.norm(h.view(B, T // TOK, TOK, d).mean(2))).squeeze(-1)
        return self.out(self.norm(h[:, ::TOK])).squeeze(-1)                     # (B, N): the speakers' NAME cells


def block(d, heads, per=1):
    """One transformer layer; per > 1: an expert made of that many layers (one expert, one step of the loop)."""
    if per == 1:
        return nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
    return nn.Sequential(*[nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
                           for _ in range(per)])


class LocalInverse(nn.Module):
    """The Dreamer's local model of a rewrite: given the rewrite's input x and a wanted change of its output dy,
    the change of the input that gives it. Learned from forward runs only (small random input changes around x)."""

    def __init__(self, d, heads):
        super().__init__()
        self.inp = nn.Linear(2 * d, d)
        self.body = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, dy):
        """dy itself (a rewrite is residual: it changes its input a little) plus a learned correction, 0 at first."""
        scale = dy.flatten(1).norm(dim=1)[:, None, None] / dy[0].numel() ** 0.5 + 1e-8     # works in unit size
        h = self.inp(torch.cat([dy / scale, x / (x.std() + 1e-8)], -1))
        return dy + self.out(self.body(h)) * scale


class DreamModel(nn.Module):
    """D(x, v, g): the wanted change of a rewrite's input. Works in units of v's size; answer 0 at first."""

    def __init__(self, d, heads, form="free"):
        super().__init__()
        self.form = form
        self.inp = nn.Linear(3 * d + 2, d)
        self.body = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, d if form == "free" else 2)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, 0.0 if form == "free" else -4.0)

    def forward(self, x, v, g, flag):
        s = v.flatten(1).norm(dim=1)[:, None, None] / v[0].numel() ** 0.5 + 1e-8
        f = torch.full_like(x[..., :1], float(flag))
        gn = g.flatten(1).norm(dim=1)[:, None, None] / g[0].numel() ** 0.5           # the hint: its direction (in
        r = torch.log((gn + 1e-12) / s).clamp(-10, 10) * (gn > 0)                    # v's units) and its size
        h = self.inp(torch.cat([x / (x.std() + 1e-8), v / s, g / (gn + 1e-12), f, r.expand_as(f)], -1))
        if self.form == "free":
            return torch.nan_to_num(self.out(self.body(h)) * s)
        w = F.softplus(self.out(self.body(h)))              # mix: per cell, weights >= 0 of the hint's direction and v
        return torch.nan_to_num(w[..., :1] * g / (gn + 1e-12) * s + w[..., 1:] * v)


def n_params(*mods):
    return sum(p.numel() for m in mods for p in m.parameters())


def run(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device(a.device)
    if a.method == "tf":
        emb, blocks, read = Embed(a.d).to(dev), nn.ModuleList(block(a.d, a.heads) for _ in range(a.layers)).to(dev), \
            Readout(a.d, a.read).to(dev)
        mods = [emb, blocks, read]
    else:
        emb, blk, read = Embed(a.d).to(dev), block(a.d, a.heads, a.per).to(dev), Readout(a.d, a.read).to(dev)
        mods = [emb, blk, read]
    params = n_params(*mods)
    opt = torch.optim.AdamW([p for m in mods for p in m.parameters()], lr=a.lr, weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.updates))))

    def forward(tok, ids, k=None):
        h = emb(tok, ids)
        if a.method == "tf":
            for b in blocks:
                h = b(h)
        else:
            for _ in range(a.kmax if k is None else k):
                h = blk(h)
        return read(h)

    egen = torch.Generator().manual_seed(12345)
    tests = {N: [t.to(dev) for t in puzzles(a.n_test, N, egen)] for N in range(2, 9)}

    def evaluate(k=None):
        for m in mods:
            m.eval()
        res = {}
        with torch.no_grad():
            for N, (tok, ids, ans) in tests.items():
                right = 0
                for i in range(0, a.n_test, 500):
                    pred = forward(tok[i:i + 500], ids[i:i + 500], k) > 0
                    right += int((pred == (ans[i:i + 500] > 0.5)).all(-1).sum())
                res[N] = round(right / a.n_test, 4)
        for m in mods:
            m.train()
        return res

    if a.method == "dreamer" and a.prop in ("ltp", "sens"):
        inv = LocalInverse(a.d, a.heads).to(dev)               # sens: the same shape, read as a sensitivity model
        iopt = torch.optim.AdamW(inv.parameters(), lr=a.lr, weight_decay=0.01)
    if a.method == "dreamer" and a.prop == "dream":
        inv = DreamModel(a.d, a.heads, a.dform).to(dev)
        iopt = torch.optim.AdamW(inv.parameters(), lr=a.lr, weight_decay=0.01)
    if a.method == "dreamer" and a.prop in ("tp", "jac"):
        inv = block(a.d, a.heads, a.per).to(dev)                  # the Dreamer's inverse of one rewrite
        iopt = torch.optim.AdamW(inv.parameters(), lr=a.lr, weight_decay=0.01)

    def draw_k():
        """kmin..kmax; with --kmix p, a draw from 0..kmin-1 with chance p (the early rewrites learn sometimes)."""
        if a.kmix > 0 and a.kmin > 0 and float(torch.rand(1, generator=gen)) < a.kmix:
            return int(torch.randint(0, a.kmin, (1,), generator=gen))
        return int(torch.randint(a.kmin, a.kmax + 1, (1,), generator=gen))

    def wanted_end(hn, ans):
        """The readout's own gradient gives the wanted final cells (a step of relative size beta)."""
        hn = hn.clone().requires_grad_()
        ce = F.binary_cross_entropy_with_logits(read(hn), ans)
        g, = torch.autograd.grad(ce, hn)
        cells = hn.detach() if a.read == "statement" else hn.detach()[:, ::TOK]
        if a.size == "raw":                                     # the readout's gradient as is: with --beta 1 and the
            return (hn - a.beta * 0.5 * hn.shape[0] * g).detach()   # exact direction back this is the gradient itself
        if a.size == "abs":                                     # per element 1: does not grow with the cells
            size = torch.full((hn.shape[0], 1, 1), float(cells[0].numel()) ** 0.5, device=hn.device)
        else:                                                   # relative to the cells' own size
            size = cells.flatten(1).norm(dim=1)[:, None, None]
        if a.norm == "batch":
            g = g / (g.flatten(1).norm(dim=1).mean() + 1e-12) * size
        else:
            g = g / (g.flatten(1).norm(dim=1)[:, None, None] + 1e-12) * size
        return (hn - a.beta * g).detach()

    def checked(x, u, v, y, stats):
        """Forward check of a proposed input change u (y = the rewrite's output at x, v = its wanted change)."""
        with torch.no_grad():
            d = (blk(x + u) - y).flatten(1)
            dv, dd, vv = (d * v.flatten(1)).sum(1), (d * d).sum(1), (v.flatten(1) ** 2).sum(1)
            ok = (dv / (dd.sqrt() * vv.sqrt() + 1e-12) > a.check) & torch.isfinite(d).all(1)
            c = (dv / dd.clamp_min(1e-12)).clamp(0, 1) * ok
            stats.append((float(ok.float().mean()), float(c.sum() / ok.sum().clamp_min(1))))
        return torch.nan_to_num(u) * torch.nan_to_num(c).view(-1, *[1] * (u.dim() - 1))

    def shapley_accept(hs, wants, ans, k):
        """Per puzzle and output: 1 if its segment's Shapley value for the final loss is > 0 (forward runs only)."""
        B, P = ans.shape[0], k // a.seg + 1
        player = [t // a.seg for t in range(k + 1)]
        edits = [wants[t] - hs[t] for t in range(k + 1)]

        def worth(mask):
            with torch.no_grad():
                h = hs[0] + mask[:, player[0]].view(B, 1, 1) * edits[0]
                for t in range(1, k + 1):
                    h = blk(h) + mask[:, player[t]].view(B, 1, 1) * edits[t]
                return -F.binary_cross_entropy_with_logits(read(h), ans, reduction="none").mean(1)

        base = worth(torch.zeros(B, P, device=ans.device))
        phi = torch.zeros(B, P, device=ans.device)
        for _ in range(a.shap):
            mask, prev = torch.zeros(B, P, device=ans.device), base
            for q in torch.randperm(P, generator=gen).tolist():
                mask[:, q] = 1.0
                cur = worth(mask)
                phi[:, q] += cur - prev
                prev = cur
        acc = (phi > 0).float()
        if step_count[0] % a.every == 0:
            diag["accepted"] = [round(float(x), 2) for x in acc.mean(0)]
        return [acc[:, player[t]] for t in range(k + 1)]

    def dreamer_tp(tok, ids, ans):
        """The author's model with disputes: the wanted state goes back through the Dreamer's inverse of a rewrite
        (learned from forward runs only); every rewrite and the embedding learn towards their wanted outputs."""
        k = draw_k()
        with torch.no_grad():
            hs = [emb(tok, ids)]
            for _ in range(k):
                hs.append(blk(hs[-1]))
        ce = F.binary_cross_entropy_with_logits(read(hs[-1]), ans)       # the readout's own loss
        wants = [None] * (k + 1)
        wants[k] = wanted_end(hs[-1], ans)
        seen = []                                               # dream: (x, v, g) at every rewrite, for D's training
        stats = []                                              # --check: (share kept, mean factor of the kept)
        for t in range(k, 0, -1):
            d_out = (wants[t] - hs[t]).flatten(1).norm(dim=1)[:, None, None]
            if a.prop == "sens" and step_count[0] <= a.warm:     # warm-up: only the last rewrite learns
                wants[t - 1] = hs[t - 1]
                continue
            if a.prop in ("ltp", "sens"):                       # the Dreamer's local model at this rewrite
                with torch.no_grad():
                    step_ = inv(hs[t - 1], wants[t] - hs[t])
            elif a.prop == "dream":                             # the hint: this one rewrite's derivative applied to v
                v_ = (wants[t] - hs[t]).detach()
                if a.hint:
                    x_ = hs[t - 1].clone().requires_grad_()
                    g_, = torch.autograd.grad(blk(x_), x_, grad_outputs=v_)
                else:
                    g_ = torch.zeros_like(v_)
                seen.append((hs[t - 1], v_, g_.detach(), hs[t]))
                with torch.no_grad():
                    step_ = inv(hs[t - 1], v_, g_, a.hint)
                    if step_count[0] <= a.dwarm:                               # D learns first, its answers unused
                        step_ = torch.zeros_like(step_)
            elif a.prop == "jac":                               # diagnostic: the exact local direction (derivative
                x_ = hs[t - 1].clone().requires_grad_()         # through this one rewrite) instead of the inverse
                step_, = torch.autograd.grad(blk(x_), x_, grad_outputs=(wants[t] - hs[t]))
            else:
                with torch.no_grad():
                    step_ = inv(wants[t]) - inv(hs[t])
            step_ = step_.detach()
            if a.check > -1 and a.prop in ("dream", "jac"):
                step_ = checked(hs[t - 1], step_, wants[t] - hs[t], hs[t], stats)
            if a.resize == "keep":                              # the later change's size kept (my addition)
                step_ = step_ / (step_.flatten(1).norm(dim=1)[:, None, None] + 1e-12) * d_out
            wants[t - 1] = hs[t - 1] + a.decay * step_
        w_ = [torch.ones(ans.shape[0], device=ans.device)] * (k + 1)
        if a.shap > 0 and k > 0:
            w_ = shapley_accept(hs, wants, ans, k)
        loss = ce
        for t in range(1, k + 1):
            out = blk(hs[t - 1])
            loss = loss + (w_[t] * ((out - (out + wants[t] - hs[t]).detach()) ** 2).flatten(1).sum(1)).mean()
        e0 = emb(tok, ids)
        loss = loss + (w_[0] * ((e0 - (e0 + wants[0] - hs[0]).detach()) ** 2).flatten(1).sum(1)).mean()
        if k > 0 and a.prop == "dream":                             # D: f(x + u) - f(x) should be v, u small
            x0, v, g, y0 = (torch.cat(z) for z in zip(*seen))
            u = inv(x0, v, g, a.hint)
            vv = (v ** 2).sum().clamp_min(1e-12)                   # all v can be 0 (every proposal refused)
            il = ((blk(x0 + u) - y0 - v) ** 2).sum() / vv
            dl = il + a.lam * (u ** 2).sum() / vv
            if torch.isfinite(dl):
                iopt.zero_grad(set_to_none=True)
                dl.backward(inputs=list(inv.parameters()))
                iopt.step()
            if step_count[0] % a.every == 0:                        # how D compares with the hint used as is
                with torch.no_grad():
                    if stats:
                        diag["kept"] = round(sum(z[0] for z in stats) / len(stats), 3)
                        diag["factor"] = round(sum(z[1] for z in stats) / len(stats), 3)
                    diag["dream_err"] = round(float(il), 4)
                    diag["hint_err"] = round(float(((blk(x0 + g) - y0 - v) ** 2).sum() / vv), 4) if a.hint else None
                    diag["cos_u_g"] = round(float(F.cosine_similarity(u.flatten(1), g.flatten(1), dim=1).mean()), 3) \
                        if a.hint else None
                    diag["u_over_v"] = round(float(u.flatten(1).norm(dim=1).mean() / v.flatten(1).norm(dim=1).mean()), 3)
        elif k > 0 and a.prop == "sens":                            # the sensitivity model: forward runs only
            for _ in range(a.inv_steps):                            # <G(x, v), dx> should match <v, f(x+dx) - f(x)>
                t_ = int(torch.randint(0, k, (1,), generator=gen))
                x0, v = hs[t_], (wants[t_ + 1] - hs[t_ + 1])             # the wanted change there plus noise
                ref = (wants[k] - hs[k]).flatten(1).norm(dim=1)[:, None, None] / v[0].numel() ** 0.5
                v = v + 0.5 * ref * torch.randn_like(v)
                dx = a.sigma * x0.std() * torch.randn(a.probes, *x0.shape, device=x0.device)
                with torch.no_grad():
                    dyv = torch.stack([((blk(x0 + dx[j]) - hs[t_ + 1]) * v).flatten(1).sum(1) for j in range(a.probes)])
                g_ = inv(x0, v)
                pred = (g_[None] * dx).flatten(2).sum(2)                                   # (probes, B)
                il = ((pred - dyv) ** 2).mean() / (dyv ** 2).mean().clamp_min(1e-12)
                iopt.zero_grad(set_to_none=True)
                il.backward()
                iopt.step()
            diag["inv_rel_err"] = round(float(il), 4)
        elif k > 0 and a.prop == "ltp":                             # the local inverse: forward runs only
            for _ in range(a.inv_steps):
                t_ = int(torch.randint(0, k, (1,), generator=gen))
                x0 = hs[t_]
                dx = a.sigma * x0.std() * torch.randn_like(x0)
                with torch.no_grad():
                    dy = blk(x0 + dx) - hs[t_ + 1]
                il = ((inv(x0, dy) - dx) ** 2).sum() / (dx ** 2).sum()
                iopt.zero_grad(set_to_none=True)
                il.backward()
                iopt.step()
            diag["inv_rel_err"] = round(float(il), 4)
        elif k > 0 and a.prop == "tp":                              # the inverse learns from forward runs only
            t_ = int(torch.randint(0, k, (1,), generator=gen))
            x_in = hs[t_] + a.sigma * hs[t_].std() * torch.randn_like(hs[t_])
            with torch.no_grad():
                y_out = blk(x_in)
            il = ((inv(y_out) - x_in) ** 2).mean() / (x_in ** 2).mean()
            iopt.zero_grad(set_to_none=True)
            il.backward()
            iopt.step()
            diag["inv_rel_err"] = round(float(il), 4)
        return loss, ce

    t0, curve, diag, step_count = time.time(), [], {}, [0]
    for step in range(1, a.updates + 1):
        N = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen))
        tok, ids, ans = (t.to(dev) for t in puzzles(a.batch, N, gen))
        step_count[0] = step
        if a.method == "dreamer" and a.prop in ("tp", "jac", "ltp", "sens", "dream"):
            loss, ce = dreamer_tp(tok, ids, ans)
        elif a.method == "dreamer":
            k = draw_k()
            with torch.no_grad():
                h = emb(tok, ids)
                for _ in range(k - 1):
                    h = blk(h)
            last = blk(h) if k > 0 else emb(tok, ids)       # the last expert, with its own graph
            hn = last.detach()
            ce = F.binary_cross_entropy_with_logits(read(hn), ans)
            want = wanted_end(hn, ans)
            loss = ce + ((last - (last + want - hn).detach()) ** 2).flatten(1).sum(1).mean()
        elif a.method == "bptt":
            k = draw_k() if a.mix else a.kmax
            loss = ce = F.binary_cross_entropy_with_logits(forward(tok, ids, k), ans)
        else:
            loss = ce = F.binary_cross_entropy_with_logits(forward(tok, ids), ans)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for m in mods for p in m.parameters()], 1.0)
        opt.step()
        sched.step()
        if step % a.every == 0 or step == a.updates:
            curve.append((step, evaluate()))
            print(time.strftime("%H:%M:%S"), f"step {step}/{a.updates} ce {float(ce):.4f} test {curve[-1][1]} "
                  f"{diag} ({time.time() - t0:.0f}s)", flush=True)
    by_k = {}
    if a.method != "tf":
        by_k = {k: evaluate(k) for k in sorted({a.kmax // 2, a.kmax, 2 * a.kmax, 4 * a.kmax})}
    mem = round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else None
    return {"method": a.method, "params": params, "final": curve[-1][1], "by_rewrites": by_k, "peak_mem_mb": mem,
            "curve": curve, "seconds": round(time.time() - t0, 1), "config": vars(a), **diag}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="dreamer", choices=["bptt", "dreamer", "tf"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4, help="tf: untied layers")
    ap.add_argument("--kmin", type=int, default=0, help="loop: fewest rewrites in training")
    ap.add_argument("--per", type=int, default=1, help="loop: transformer layers in the one expert")
    ap.add_argument("--kmax", type=int, default=8, help="loop: most rewrites in training (and at test)")
    ap.add_argument("--mix", type=int, default=1, help="bptt: random number of rewrites per batch like the Dreamer")
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--read", default="speaker", choices=["speaker", "statement"])
    ap.add_argument("--prop", default="none", choices=["none", "tp", "jac", "ltp", "sens", "dream"],
                    help="dreamer: none = only the last rewrite learns; tp = wanted states carried back (disputes)")
    ap.add_argument("--hint", type=int, default=1, help="dream: 1 = D sees this rewrite's derivative applied to v")
    ap.add_argument("--lam", type=float, default=0.1, help="dream: weight of u's size in D's loss")
    ap.add_argument("--dform", default="free", choices=["free", "mix"],
                    help="dream: free = any change; mix = per cell weights >= 0 of the hint's direction and of v")
    ap.add_argument("--shap", type=int, default=0, help="Shapley acceptance of the wanted changes: M orders (0 = off)")
    ap.add_argument("--seg", type=int, default=2, help="shap: consecutive outputs per player")
    ap.add_argument("--dwarm", type=int, default=0, help="dream: updates with D learning but unused")
    ap.add_argument("--check", type=float, default=-2.0, help="dream / jac: forward check, cosine threshold (-2 = off)")
    ap.add_argument("--decay", type=float, default=1.0, help="tp: size kept per step back")
    ap.add_argument("--inv_steps", type=int, default=1, help="ltp / sens: training steps of the local model per update")
    ap.add_argument("--probes", type=int, default=4, help="sens: random input changes per training step")
    ap.add_argument("--warm", type=int, default=3000, help="sens: updates with only the last rewrite learning first")
    ap.add_argument("--resize", default="keep", choices=["keep", "none"],
                    help="tp / jac: keep the later change's size going back, or take the inverse's own size")
    ap.add_argument("--size", default="rel", choices=["rel", "abs", "raw"],
                    help="dreamer: the wanted change relative to the cells' size, or per element 1")
    ap.add_argument("--kmix", type=float, default=0.0, help="chance of 0..kmin-1 rewrites in a batch")
    ap.add_argument("--sigma", type=float, default=0.1, help="tp: noise for the inverse's training, relative")
    ap.add_argument("--norm", default="sample", choices=["sample", "batch"],
                    help="dreamer: the wanted change's size per puzzle (sample) or by the batch's mean (batch)")
    ap.add_argument("--updates", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    print("@@RESULT " + json.dumps(run(a)), flush=True)
