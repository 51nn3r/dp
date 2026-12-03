"""Non-differentiable actions in toy_em.py's chains (one table per step), and where Shapley fits (2026-12-03).

Between step k and step k+1 there is a black box the experts cannot see inside (as a command, a search, another
program): the next step gets the box's answer, not step k's value.
  --kind tool    the box is a fixed hidden permutation of the values
  --kind choice  step k also chooses which of two boxes to call: a permutation, or a lossy one (value mod 2)
  --kind and     step k has two switches; the value passes (permuted) only if both are on, else the box answers 0
The answer is toy_em's chain answer; it stays reachable (the experts can learn any encoding of the middle values)
only through the permutation (and, for 'and', with both switches on).
Arms:
  st      gradient descent (straight-through, our backprop); the box is a black box: nothing flows through it; the
          choice / switches get a gradient through a relaxation (the boxes' answers mixed by the choice's
          probabilities, the switches' product), the steps before the box get nothing
  want    the Dreamer's wishes (toy_free.py): forward questions only, also to the box ("what do you answer to v?");
          the choice / each switch: its alternatives measured one at a time, the others as they are (first order)
  shap    the same, but the switches' worth = their Shapley values over the coalition of switch changes (each change
          alone, and both together, asked of the box and the next step): joint effects are shared, not missed
  oracle  the true values as targets, the right box / both switches on
  python3 toy_tool.py --sweep         8 seeds, chains 3 and 5 -> runs/exp18_credit_table/tool_*.json/.txt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import toy_em as T

P, O = T.P, T.O
PI = torch.randperm(P, generator=torch.Generator().manual_seed(777))
LOSSY = torch.arange(P) % 2


def box(kind, z, a=None, b=None):
    """The black box's answer to value z (a: the chosen box / the first switch, b: the second switch)."""
    if kind == "tool":
        return PI[z]
    if kind == "choice":
        return torch.where(a == 0, PI[z], LOSSY[z])
    return torch.where((a == 1) & (b == 1), PI[z], torch.zeros_like(z))


def heads(kind):
    return {"tool": 0, "choice": 1, "and": 2}[kind]


def greedy(G, H, x, op, k, kind):
    """Inputs of every step, outputs, and the box's decisions (the next step's input after the box)."""
    n, B = G.shape[0], x.shape[0]
    z, ins, outs, dec = x[:, 0], [], [], []
    for t in range(n):
        ins.append(z)
        out = G[t][op[:, t], z, x[:, t + 1]].argmax(-1)
        outs.append(out)
        if t == k:
            hs = [H[j][op[:, t], z, x[:, t + 1]].argmax(-1) for j in range(heads(kind))]
            dec = hs
            z = box(kind, out, *hs)
        else:
            z = out
    return ins, outs, dec


def evaluate(G, H, n, k, kind, gen):
    x, op, z = T.make_tasks(4000, n, gen)
    ins, outs, _ = greedy(G, H, x, op, k, kind)
    return float((outs[-1] == z[:, -1]).float().mean())


def st_loss(G, H, x, op, y, k, kind):
    n = G.shape[0]
    zs = F.one_hot(x[:, 0], P).float()
    lg = None
    for t in range(n):
        lg = torch.einsum("bp,bpq->bq", zs, G[t][op[:, t], :, x[:, t + 1], :])
        p = lg.softmax(-1)
        nz = F.one_hot(lg.argmax(-1), P).float() + p - p.detach()
        if t == k:
            out = lg.argmax(-1)
            hq = []
            for j in range(heads(kind)):                              # choice / switches: straight-through
                q = torch.einsum("bp,bpq->bq", zs, H[j][op[:, t], :, x[:, t + 1], :]).softmax(-1)
                hq.append(F.one_hot(q.argmax(-1), 2).float() + q - q.detach())
            if kind == "tool":
                nz = F.one_hot(PI[out], P).float()                    # black box: no gradient to step k
            elif kind == "choice":
                nz = hq[0][:, :1] * F.one_hot(PI[out], P).float() + hq[0][:, 1:] * F.one_hot(LOSSY[out], P).float()
            else:
                on = hq[0][:, 1:] * hq[1][:, 1:]
                nz = on * F.one_hot(PI[out], P).float() + (1 - on) * F.one_hot(torch.zeros_like(out), P).float()
        zs = nz
    return F.cross_entropy(lg, y)


def wishes(G, H, x, op, y, k, kind, shap):
    """Wishes of every step's value and of the box's choice / switches, by forward questions only."""
    n, B = G.shape[0], x.shape[0]
    ar = torch.arange(B)
    ins, outs, dec = greedy(G, H, x, op, k, kind)
    M = [torch.softmax(G[t][op[:, t], :, x[:, t + 1], :], -1) for t in range(n)]      # (B, P_in, P_out)
    wv = [None] * n
    wh = [None] * heads(kind)
    p = M[n - 1][ar, ins[n - 1]]
    wv[n - 1] = F.one_hot(y, P).float() - p
    for t in range(n - 1, 0, -1):
        s_in = torch.einsum("buq,bq->bu", M[t].log(), wv[t])                 # worth of each input u of step t
        s_in = s_in - s_in[ar, ins[t]][:, None]                              # relative to the input it has
        if t - 1 == k:                                                       # step t's input is the box's answer
            vals = torch.arange(P)[None].expand(B, P)
            A = s_in.gather(1, box(kind, vals, *[d[:, None].expand(B, P) for d in dec]))
            hq = [torch.softmax(H[j][op[:, k], ins[k], x[:, k + 1]], -1) for j in range(heads(kind))]
            out = outs[k]
            if kind == "choice":
                alt = torch.stack([s_in[ar, box(kind, out, torch.full_like(out, c))] for c in (0, 1)], 1)
                wh[0] = hq[0] * (alt - (hq[0] * alt).sum(-1, keepdim=True))
            elif kind == "and":
                a, b = dec
                def worth(aa, bb):
                    return s_in[ar, box(kind, out, aa, bb)]
                if shap:                                                     # Shapley over the two switch changes
                    v0, va, vb, vab = worth(a, b), worth(1 - a, b), worth(a, 1 - b), worth(1 - a, 1 - b)
                    fa = 0.5 * ((va - v0) + (vab - vb))
                    fb = 0.5 * ((vb - v0) + (vab - va))
                else:                                                        # first order: one change at a time
                    fa, fb = worth(1 - a, b) - worth(a, b), worth(a, 1 - b) - worth(a, b)
                for j, (cur, f) in enumerate(((a, fa), (b, fb))):
                    alt = torch.zeros(B, 2)
                    alt[ar, 1 - cur] = f
                    wh[j] = hq[j] * (alt - (hq[j] * alt).sum(-1, keepdim=True))
        else:
            A = s_in
        q = M[t - 1][ar, ins[t - 1]]
        wv[t - 1] = q * (A - (q * A).sum(-1, keepdim=True))
    return wv, wh, ins


def run(arm, n, seed, kind, k=None, updates=1500, B=256, lr=0.05, init=0.1, every=100):
    gen = torch.Generator().manual_seed(seed)
    k = (n - 2) // 2 if k is None else k                       # the box sits after step k (chain3: after 0; chain5: after 1)
    G = (init * torch.randn((n, O, P, P, P), generator=gen)).requires_grad_()
    H = [(init * torch.randn((O, P, P, 2), generator=gen)).requires_grad_() for _ in range(heads(kind))]
    opt = torch.optim.Adam([G] + H, lr=lr)
    egen = torch.Generator().manual_seed(1000 + seed)
    curve, first, t0 = [], None, time.time()
    for step in range(1, updates + 1):
        x, op, z = T.make_tasks(B, n, gen)
        y = z[:, -1]
        opt.zero_grad()
        if arm == "st":
            st_loss(G, H, x, op, y, k, kind).backward()
        elif arm == "oracle":
            loss = 0.0
            zin = x[:, 0]
            for t in range(n):
                loss = loss + F.cross_entropy(G[t][op[:, t], zin, x[:, t + 1]], z[:, t])
                if t == k:
                    for j in range(heads(kind)):
                        right = torch.full_like(zin, 0 if kind == "choice" else 1)
                        loss = loss + F.cross_entropy(H[j][op[:, t], zin, x[:, t + 1]], right)
                    zin = box(kind, z[:, t], *([torch.zeros_like(zin)] if kind == "choice" else
                                              [torch.ones_like(zin)] * heads(kind)))
                else:
                    zin = z[:, t]
            loss.backward()
        else:
            with torch.no_grad():
                Gd, Hd = G.detach(), [h.detach() for h in H]
                wv, wh, ins = wishes(Gd, Hd, x, op, y, k, kind, arm == "shap")
            gG = torch.zeros_like(G)
            for t in range(n):
                gG[t].index_put_((op[:, t], ins[t], x[:, t + 1]), -wv[t] / B, accumulate=True)
            G.grad = gG
            for j in range(heads(kind)):
                gH = torch.zeros_like(H[j])
                gH.index_put_((op[:, k], ins[k], x[:, k + 1]), -wh[j] / B, accumulate=True)
                H[j].grad = gH
        opt.step()
        if step % every == 0 or step == updates:
            acc = evaluate(G.detach(), [h.detach() for h in H], n, k, kind, egen)
            curve.append((step, round(acc, 4)))
            if first is None and acc >= 0.9:
                first = step
    acc = evaluate(G.detach(), [h.detach() for h in H], n, k, kind, egen)
    return {"arm": arm, "kind": kind, "n": n, "seed": seed, "acc": round(acc, 4), "first_0.9": first, "curve": curve,
            "seconds": round(time.time() - t0, 1)}


def sweep(kinds=("tool", "choice", "and"), arms=("st", "want", "shap", "oracle"), seeds=range(8)):
    out = Path("runs/exp18_credit_table")
    out.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        rows = []
        for n in (3, 5):
            for arm in arms:
                if arm == "shap" and kind != "and":
                    continue
                for s in seeds:
                    r = run(arm, n, s, kind)
                    rows.append({k_: r[k_] for k_ in ("arm", "n", "seed", "acc", "first_0.9")})
                    print(kind, json.dumps(rows[-1]), flush=True)
        (out / f"tool_{kind}.json").write_text(json.dumps(rows, indent=1))
        lines = [f"### box: {kind}", "| arm | chain3 mean | solved | chain5 mean | solved |", "|---|---|---|---|---|"]
        for arm in arms:
            cells = []
            for n in (3, 5):
                a = [r["acc"] for r in rows if r["arm"] == arm and r["n"] == n]
                if a:
                    cells += [f"{sum(a) / len(a):.2f}", f"{sum(v >= 0.9 for v in a)} of {len(a)}"]
            if cells:
                lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        (out / f"tool_{kind}.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--arm", default="want")
    ap.add_argument("--kind", default="tool")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.sweep:
        sweep()
    else:
        r = run(a.arm, a.n, a.seed, a.kind)
        print(json.dumps({k_: r[k_] for k_ in ("arm", "kind", "n", "seed", "acc", "first_0.9", "seconds")}))
