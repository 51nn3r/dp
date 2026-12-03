"""Gradient-free credit on toy_em.py's chains (one table per step): can it reach gradient descent's level (st: chain3
0.90, 5 of 8 seeds solved; chain5 0.80, 4 of 8; runs/exp18_credit_table/toy_seeds8.txt)?

The experts are count tables: C[t, op, u, x, z] = votes for output z at input (op_t, z_t-1 = u, x_t+1). A step outputs
its most voted value; its probabilities, where a method uses them, are the votes normalised with a small prior. Votes
fade by `decay` per update. No gradient anywhere: the Dreamer only asks the experts forward questions and counts.
Methods (each gives every step of every task a target value; the step votes for it at the input it had there):
  oracle   targets = the true intermediate values (the ceiling)
  root     only the last step, towards the answer (the floor)
  sem      the author's measured costs as a distribution: K explanations per task drawn from p(path | inputs, answer)
           with the experts' own probabilities (forward filter, backward draw); each path's steps get 1 / K vote
  tp       explanation backwards: the last step must output the answer; if it does not, either its input is blamed
           (an input that would make it output the wanted value, asked of the expert itself, becomes the wanted value
           of the step before) or the step itself is taught; the choice: --blame
  python3 toy_free.py --method sem --n 5 --seed 0
  python3 toy_free.py --sweep NAME            8 seeds, chains 3 and 5 -> runs/exp18_credit_table/free_NAME.json/.txt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import toy_em as T

P, O = T.P, T.O


def probs(C, alpha):
    return (C + alpha) / (C + alpha).sum(-1, keepdim=True)


def chain_mats(C, x, op, alpha):
    """M[t] (B, P_in, P_out): each task's transition probabilities at its op and next input."""
    n, B = op.shape[1], op.shape[0]
    pr = probs(C, alpha)
    return [pr[t][op[:, t], :, x[:, t + 1], :] for t in range(n)]


def greedy(C, x, op):
    n, B = op.shape[1], op.shape[0]
    tab = C.argmax(-1)                                   # (n, O, P, P)
    z, path = x[:, 0], []
    for t in range(n):
        z = tab[t][op[:, t], z, x[:, t + 1]]
        path.append(z)
    return torch.stack(path, 1)


def sem_paths(C, x, op, y, K, alpha, gen, temp=1.0):
    """K paths per task drawn from p(path | x, answer) under the experts' probabilities (sharpened by 1 / temp)."""
    n, B = op.shape[1], op.shape[0]
    M = [m ** (1.0 / temp) for m in chain_mats(C, x, op, alpha)]
    M = [m / m.sum(-1, keepdim=True) for m in M]
    ar = torch.arange(B)
    fwd = [M[0][ar, x[:, 0]]]                             # (B, P): p(z_0)
    for t in range(1, n - 1):
        fwd.append(torch.einsum("bu,buz->bz", fwd[-1], M[t]))
    paths = torch.zeros(K, B, n, dtype=torch.long)
    for k in range(K):
        z = y.clone()
        paths[k, :, n - 1] = z
        for t in range(n - 1, 0, -1):
            w = fwd[t - 1] * M[t][ar, :, z]               # p(z_t-1 = u | ...) * p(z_t | u)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-30)
            z = torch.multinomial(w, 1, generator=gen)[:, 0]
            paths[k, :, t - 1] = z
    return paths


def tp_targets(C, x, op, y, path, blame, gen, alpha):
    """Backward explanation; returns (targets (B, n), taught (B, n) bool): which steps vote and for what, at the input
    they get in the explanation (the real one, or the one the explanation wants from the step before)."""
    n, B = op.shape[1], op.shape[0]
    tab = C.argmax(-1)
    pr = probs(C, alpha)
    ar = torch.arange(B)
    want = y.clone()
    tgt = torch.zeros(B, n, dtype=torch.long)
    inp = torch.zeros(B, n, dtype=torch.long)            # the input each step has in the explanation
    for t in range(n - 1, -1, -1):
        cur_in = path[:, t - 1] if t > 0 else x[:, 0]
        out = tab[t][op[:, t], :, x[:, t + 1]]           # (B, P_in): what the expert outputs for every input
        ok_now = out[ar, cur_in] == want
        pre = out == want[:, None]                       # inputs that would give the wanted value
        has = pre.any(-1)
        if t == 0:
            blame_in = torch.zeros(B, dtype=torch.bool)
        elif blame == "always":
            blame_in = has
        elif blame == "half":
            blame_in = has & (torch.rand(B, generator=gen) < 0.5)
        elif blame == "conf":                            # blame the input where the expert is sure of its output
            conf = pr[t][op[:, t], cur_in, x[:, t + 1]].max(-1).values
            blame_in = has & (torch.rand(B, generator=gen) < conf)
        else:
            raise ValueError(blame)
        blame_in = blame_in & ~ok_now
        # the wanted input: the preimage closest in the experts' own belief: most probable under the step before
        if t > 0:
            prev_out = pr[t - 1][op[:, t - 1], (path[:, t - 2] if t > 1 else x[:, 0]), x[:, t]]   # (B, P)
            score = torch.where(pre, prev_out + 1e-6 * torch.rand(B, P, generator=gen), torch.full_like(prev_out, -1.0))
            new_in = score.argmax(-1)
        else:
            new_in = cur_in
        my_in = torch.where(blame_in, new_in, cur_in)
        tgt[:, t], inp[:, t] = want, my_in
        want = torch.where(blame_in, new_in, cur_in) if t > 0 else want
    return tgt, inp


def want_vectors(S, M, path, x, y):
    """Graded explanation backwards, from forward questions only. S[t] (B, P_in, P_out): expert t's scores (log
    probabilities) for every output at every input of this task; M[t] the probabilities. The last step wants the
    answer up and the rest down in proportion to what it now gives them; a step's wish for each of its own values v
    = how far the next expert's scores at input v go the next step's wished way; weighted by how the step now gives
    its values (what it can move). Returns w[t] (B, P): + = wanted more."""
    n, B = len(S), y.shape[0]
    ar = torch.arange(B)
    ins = [x[:, 0]] + [path[:, t] for t in range(n - 1)]
    p = M[n - 1][ar, ins[n - 1]]
    w = [None] * n
    w[n - 1] = torch.nn.functional.one_hot(y, P).float() - p
    for t in range(n - 1, 0, -1):
        s_ = torch.einsum("bvq,bq->bv", S[t], w[t])             # each own value v: the next step's scores at v, wished way
        p = M[t - 1][ar, ins[t - 1]]
        w[t - 1] = p * (s_ - (p * s_).sum(-1, keepdim=True))
    return w, ins


def run(method, n, seed, updates=1500, B=256, decay=0.02, alpha=0.1, K=8, blame="conf", temp=1.0, every=100,
        learn="scores", scores="soft", lr=0.05, init=0.1):
    """method want: learn 'scores' = experts keep a score table G (log-odds of their outputs) and move it towards
    the wishes (Adam on G with the wish as the direction: the expert's own rule; no derivative through anything);
    learn 'votes' = count tables, a vote for the most wished value. scores 'hard': the experts give only their
    output (scores of a near one-hot), for the check that graded scores are what carries the signal."""
    gen = torch.Generator().manual_seed(seed)
    C = 1e-3 * torch.rand((n, O, P, P, P), generator=gen)
    G = (init * torch.randn((n, O, P, P, P), generator=gen)).requires_grad_(False)
    gopt = torch.optim.Adam([G.requires_grad_()], lr=lr) if method == "want" and learn == "scores" else None
    egen = torch.Generator().manual_seed(1000 + seed)
    curve, first, t0 = [], None, time.time()
    for step in range(1, updates + 1):
        x, op, z = T.make_tasks(B, n, gen)
        y = z[:, -1]
        if method == "want" and learn == "scores":
            C = G.detach()                                         # the expert's outputs come from its scores
        path = greedy(C, x, op)
        if method != "want" or learn != "scores":
            C *= 1 - decay
        if method == "oracle":
            prev = x[:, 0]
            for t in range(n):
                C[t].index_put_((op[:, t], prev, x[:, t + 1], z[:, t]), torch.ones(B), accumulate=True)
                prev = z[:, t]
        elif method == "root":
            prev = path[:, -2] if n > 1 else x[:, 0]
            C[n - 1].index_put_((op[:, -1], prev, x[:, -1], y), torch.ones(B), accumulate=True)
        elif method == "sem":
            paths = sem_paths(C, x, op, y, K, alpha, gen, temp)
            for k in range(K):
                prev = x[:, 0]
                for t in range(n):
                    C[t].index_put_((op[:, t], prev, x[:, t + 1], paths[k, :, t]), torch.full((B,), 1.0 / K),
                                    accumulate=True)
                    prev = paths[k, :, t]
        elif method == "want":
            with torch.no_grad():
                if learn == "scores":
                    M = [torch.softmax(G[t][op[:, t], :, x[:, t + 1], :], -1) for t in range(n)]
                else:
                    M = chain_mats(C, x, op, alpha)
                if scores == "hard":
                    M = [0.9 * torch.nn.functional.one_hot(m.argmax(-1), P).float() + 0.1 / P for m in M]
                S = [m.log() for m in M]
                w, ins = want_vectors(S, M, path, x, y)
            if learn == "scores":
                d = torch.zeros_like(G)
                for t in range(n):
                    d[t].index_put_((op[:, t], ins[t], x[:, t + 1]), -w[t] / B, accumulate=True)
                gopt.zero_grad()
                G.grad = d                                           # the wish, as the direction of the expert's own step
                gopt.step()
            elif learn == "votes_soft":                              # the vote spread over the wished values
                for t in range(n):
                    wp = w[t].clamp_min(0)
                    wp = wp / wp.sum(-1, keepdim=True).clamp_min(1e-12)
                    C[t].index_put_((op[:, t], ins[t], x[:, t + 1]), wp, accumulate=True)
            else:
                for t in range(n):
                    C[t].index_put_((op[:, t], ins[t], x[:, t + 1], w[t].argmax(-1)), torch.ones(B), accumulate=True)
        elif method == "tp":
            tgt, inp = tp_targets(C, x, op, y, path, blame, gen, alpha)
            for t in range(n):
                C[t].index_put_((op[:, t], inp[:, t], x[:, t + 1], tgt[:, t]), torch.ones(B), accumulate=True)
        else:
            raise ValueError(method)
        if step % every == 0 or step == updates:
            if method == "want" and learn == "scores":
                C = G.detach()
            acc, _ = T.evaluate(20.0 * torch.nn.functional.one_hot(C.argmax(-1), P).float(), n, 0, egen)
            curve.append((step, round(acc, 4)))
            if first is None and acc >= 0.9:
                first = step
    if method == "want" and learn == "scores":
        C = G.detach()
    acc, per = T.evaluate(20.0 * torch.nn.functional.one_hot(C.argmax(-1), P).float(), n, 0, egen)
    return {"method": method, "n": n, "seed": seed, "acc": round(acc, 4), "per_step": per, "first_0.9": first,
            "curve": curve, "seconds": round(time.time() - t0, 1)}


def sweep(name, variants, lengths=(3, 5), seeds=range(8)):
    out = Path("runs/exp18_credit_table")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in lengths:
        for label, kw in variants:
            for s in seeds:
                r = run(n=n, seed=s, **kw)
                rows.append({"label": label, "n": n, "seed": s, "acc": r["acc"], "first_0.9": r["first_0.9"]})
                print(json.dumps(rows[-1]), flush=True)
            (out / f"free_{name}.json").write_text(json.dumps(rows, indent=1))
    lines = ["| method | " + " | ".join(f"chain{n} mean | solved" for n in lengths) + " |",
             "|---" * (1 + 2 * len(lengths)) + "|"]
    for label, _ in variants:
        cells = []
        for n in lengths:
            a = [r["acc"] for r in rows if r["label"] == label and r["n"] == n]
            cells += [f"{sum(a) / len(a):.2f}", f"{sum(v >= 0.9 for v in a)} of {len(a)}"]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    (out / f"free_{name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="sem")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--blame", default="conf")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--updates", type=int, default=1500)
    a = ap.parse_args()
    r = run(a.method, a.n, a.seed, updates=a.updates, decay=a.decay, alpha=a.alpha, K=a.K, blame=a.blame, temp=a.temp)
    print(json.dumps({k: r[k] for k in ("method", "n", "seed", "acc", "per_step", "first_0.9", "seconds")}))
