"""Experiment 18 on the toy chain (toy_em.py): can local learning towards a computed credit table match gradient descent?

The chain and the tasks are toy_em.py's: step t draws z_t from softmax(theta[op_t, z_t-1, x_t+1]); only the final
answer is known. The references: st (greedy run, straight-through gradient through the chain = our backprop) and marg
(exact gradient of log p(answer)). New, without any gradient through the chain:
  table    for every step t and every value v it could output: run the rest of the chain greedily with the real
           experts (forward only) and read the last step's log-probability of the answer: Q_t(v). Step t learns
           -sum_v p_t(v) Q_t(v) (all values at once, nothing sampled); the last step learns the answer. This is what
           st estimates by a first-order expansion, computed exactly by finite differences instead.
  tablece  the same table, step t learns towards softmax(Q_t) by cross-entropy (a target, as in the author's design).
  dtable   the table computed from the Dreamer's copy of the expert instead of the expert: a second table phi that
           only imitates what the expert did on the real runs (KL to the expert's distribution on the inputs met);
           the copy is all the Dreamer knows of the later steps.
  python3 toy_table.py --sweep        results: runs/exp18_credit_table/toy.json (+ .txt)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import toy_em as T

P = T.P


def q_table(lm, x0, y):
    """Q[t, b, v] = log p_last(y) when step t outputs v and the later steps run greedily (lm: log-probs, no grad)."""
    n, B = lm.shape[:2]
    ar = torch.arange(B)
    path = T.greedy_path(lm, x0)
    Q = torch.zeros(n, B, P)
    arP = torch.arange(B * P)
    for t in range(n - 1):
        z = torch.arange(P).repeat(B)                       # (B*P): every alternative v of step t, per task
        bi = ar.repeat_interleave(P)
        for s in range(t + 1, n - 1):
            z = lm[s][bi, z].argmax(-1)
        Q[t] = lm[n - 1][bi, z, y[bi]].view(B, P)
    return path, Q


def q_table_soft(lm, x0, y, tau):
    """Q[t, b, v] = log p(answer) when step t outputs v and the later steps pass on a distribution: each middle step's
    softmax(log-probs / tau) (tau -> 0: the greedy run; 1: the exact average over the later steps' own draws), the last
    step its own probability of the answer. Forward passes of the experts only."""
    n, B = lm.shape[:2]
    Q = torch.zeros(n, B, P)
    bi = torch.arange(B).repeat_interleave(P)
    for t in range(n - 1):
        d = F.one_hot(torch.arange(P).repeat(B), P).float()           # (B*P, P) distribution of z_t
        for s_ in range(t + 1, n - 1):
            d = torch.einsum("rp,rpq->rq", d, (lm[s_][bi] / tau).softmax(-1))
        Q[t] = torch.log((d * lm[n - 1][bi, :, y[bi]].exp()).sum(-1) + 1e-30).view(B, P)
    return Q


def table_loss(lm, lmd, x0, y, B, form, tau=None):
    """lm: the experts' log-probs (with grad) for learning; lmd: what computes the table (expert or copy, no grad)."""
    with torch.no_grad():
        Q = q_table(lmd, x0, y)[1] if tau is None else q_table_soft(lmd, x0, y, tau)
        path = T.greedy_path(lm.detach(), x0)               # the real run's inputs (the copy only computes Q)
    ar = torch.arange(B)
    prev, tot = x0, 0.0
    n = lm.shape[0]
    for t in range(n - 1):
        lp = lm[t][ar, prev]                                # (B, P) step t's log-probs at its real input
        if form == "ce":
            tot = tot - (Q[t].softmax(-1) * lp).sum()
        else:
            tot = tot - (lp.exp() * Q[t]).sum()
        prev = path[:, t]
    tot = tot - lm[n - 1][ar, prev, y].sum()
    return tot / B


def copy_grad_loss(theta, phi, x, op, y, share):
    """dgrad: step t's logits come from the expert (theta); what follows is the Dreamer's copy (phi), run greedily
    with straight-through one-hots as in st, so the error at the answer reaches step t through the copy only. The
    experts are never differentiated through each other; phi gets no update from this loss."""
    n, B = op.shape[1], op.shape[0]
    tot = 0.0
    with torch.no_grad():
        prefix = [F.one_hot(x[:, 0], P).float()]
        for t in range(n - 1):
            th = theta if share else theta[t]
            L = th[op[:, t], :, x[:, t + 1], :]
            prefix.append(F.one_hot(torch.einsum("bp,bpq->bq", prefix[-1], L).argmax(-1), P).float())
    phd = phi.detach()
    for t in range(n):
        th = theta if share else theta[t]
        lg = torch.einsum("bp,bpq->bq", prefix[t], th[op[:, t], :, x[:, t + 1], :])
        for s_ in range(t + 1, n):
            p = lg.softmax(-1)
            zs = F.one_hot(lg.argmax(-1), P).float() + p - p.detach()
            ph = phd if share else phd[s_]
            lg = torch.einsum("bp,bpq->bq", zs, ph[op[:, s_], :, x[:, s_ + 1], :])
        tot = tot + F.cross_entropy(lg, y)
    return tot


def run(method, n, seed, updates=1500, B=256, lr=0.05, init=0.1, every=100, share=0, tau=None):
    """share 0: every position its own table (the hard case, toy_em's main sweep); 1: one shared table."""
    if method.startswith("h"):
        return run_hard(method, n, seed, updates=updates, B=B,
                        smooth=0.5 if "s5" in method else 0.3 if "s3" in method else 0.1,
                        decay=0.01 if "slow" in method else 0.05)
    if method in ("st", "marg"):
        return T.run(method, n, seed, updates=updates, B=B, lr=lr, init=init, every=every, share=share)
    gen = torch.Generator().manual_seed(seed)
    shape = (T.O, P, P, P) if share else (n, T.O, P, P, P)
    theta = (init * torch.randn(shape, generator=gen)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=lr)
    phi = (init * torch.randn(shape, generator=gen)).requires_grad_()   # the Dreamer's copy
    popt = torch.optim.Adam([phi], lr=lr)
    egen = torch.Generator().manual_seed(1000 + seed)
    curve, first = [], None
    t0 = time.time()
    for step in range(1, updates + 1):
        x, op, z = T.make_tasks(B, n, gen)
        y, x0 = z[:, -1], x[:, 0]
        lm = T.log_trans(theta, x, op, share)
        if method == "dgradx":                         # check: the copy is exact (then this is st)
            loss = copy_grad_loss(theta, theta.detach(), x, op, y, share)
        elif method in ("dtable", "dgrad", "dgradp", "dgradp5"):
            with torch.no_grad():                       # the copy learns what the expert did on this real run
                path = T.greedy_path(lm.detach(), x0)
            ar = torch.arange(B)
            for _ in range(5 if method == "dgradp5" else 1):
                lc = T.log_trans(phi, x, op, share)
                prev, kl = x0, 0.0
                for t in range(n):
                    if method in ("dgradp", "dgradp5"):  # the Dreamer asks the expert about every input value
                        kl = kl + F.kl_div(lc[t], lm[t].detach(), log_target=True, reduction="batchmean") / P
                    else:
                        kl = kl + F.kl_div(lc[t][ar, prev], lm[t][ar, prev].detach(), log_target=True,
                                           reduction="batchmean")
                    prev = path[:, t]
                popt.zero_grad()
                kl.backward()
                popt.step()
            if method in ("dgrad", "dgradp", "dgradp5"):
                loss = copy_grad_loss(theta, phi, x, op, y, share)
            else:
                lmd = T.log_trans(phi, x, op, share).detach()
                loss = table_loss(lm, lmd, x0, y, B, "pg", tau)
        else:
            loss = table_loss(lm, lm.detach(), x0, y, B, "ce" if method == "tablece" else "pg", tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0 or step == updates:
            acc, per = T.evaluate(theta.detach(), n, share, egen)
            curve.append((step, round(acc, 4)))
            if first is None and acc >= 0.9:
                first = step
    acc, per = T.evaluate(theta.detach(), n, share, egen)
    return {"method": method, "n": n, "seed": seed, "acc": round(acc, 4), "per_step": per, "first_0.9": first,
            "curve": curve, "seconds": round(time.time() - t0, 1)}


def sweep(share=0):
    out = Path("runs/exp18_credit_table")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (2, 3, 5):
        for method in ("st", "marg", "table", "tablece", "dtable"):
            for seed in (0, 1, 2):
                r = run(method, n, seed, share=share)
                rows.append({k: r[k] for k in ("method", "n", "seed", "acc")} | {"first_0.9": r.get("first_0.9")})
                print(json.dumps(rows[-1]), flush=True)
    tag = "" if share == 0 else "_shared"
    (out / f"toy{tag}.json").write_text(json.dumps(rows, indent=1))
    lines = ["| method | chain2 | chain3 | chain5 |", "|---|---|---|---|"]
    for m in ("st", "marg", "table", "tablece", "dtable"):
        cells = []
        for n in (2, 3, 5):
            a = [r["acc"] for r in rows if r["method"] == m and r["n"] == n]
            cells.append(f"{sum(a) / len(a):.2f} ({', '.join(f'{v:.2f}' for v in a)})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (out / f"toy{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


METHODS8 = ("st", "marg", "dgrad", "table", "dgradp", "dgradx", "dgradp5", "horacle", "hroot", "hdream")


def sweep8():
    """More seeds (the toy's spread between seeds is large): st, marg, dgrad, table on chains 3 and 5, seeds 0..7."""
    out = Path("runs/exp18_credit_table")
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((out / "toy_seeds8.json").read_text()) if (out / "toy_seeds8.json").exists() else []
    done = {(r["method"], r["n"], r["seed"]) for r in rows}
    for n in (3, 5):
        for method in METHODS8:
            for seed in range(8):
                if (method, n, seed) in done:
                    continue
                r = run(method, n, seed)
                rows.append({"method": method, "n": n, "seed": seed, "acc": r["acc"], "first_0.9": r.get("first_0.9")})
                print(json.dumps(rows[-1]), flush=True)
            (out / "toy_seeds8.json").write_text(json.dumps(rows, indent=1))
    lines = ["| method | chain3 mean | solved (>= 0.9) | chain5 mean | solved (>= 0.9) |", "|---|---|---|---|---|"]
    for m in METHODS8:
        cells = []
        for n in (3, 5):
            a = [r["acc"] for r in rows if r["method"] == m and r["n"] == n]
            cells += [f"{sum(a) / len(a):.2f}", f"{sum(v >= 0.9 for v in a)} of {len(a)}"]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (out / "toy_seeds8.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ============================================================================================ experts with no gradient
def run_hard(method, n, seed, updates=1500, B=256, decay=0.05, smooth=0.1, copy_steps=5, lr=0.05, every=100):
    """Experts that are not differentiable at all: hard tables (one value per input), each learning only by counting
    target values at the inputs it met (votes decay by `decay` at every met input; output = the most voted value).
      horacle  targets = the true values (the ceiling for such experts)
      hroot    only the last step learns, its target = the answer (the floor)
      hdream   targets from the Dreamer: its copy (soft tables, label smoothing `smooth`, learned from the experts'
               answers on every input: forward questions only) carries the answer's error back along the real run; the
               target of step t = the value whose one-hot most lowers the error (first order through the copy); the
               last step's target = the answer
    Same chains and evaluation as toy_em.py (one table per step)."""
    gen = torch.Generator().manual_seed(seed)
    votes = 1e-3 * torch.rand((n, T.O, P, P, P), generator=gen)          # tiny random votes: a random start
    phi = torch.zeros((n, T.O, P, P, P), requires_grad=True)
    popt = torch.optim.Adam([phi], lr=lr)
    egen = torch.Generator().manual_seed(1000 + seed)
    curve, first, t0 = [], None, time.time()

    def logits():                                                         # the hard experts as (huge) logits
        return 20.0 * F.one_hot(votes.argmax(-1), P).float()

    for step in range(1, updates + 1):
        x, op, z = T.make_tasks(B, n, gen)
        y, x0 = z[:, -1], x[:, 0]
        ar = torch.arange(B)
        table = votes.argmax(-1)                                          # (n, O, P_prev, P_x) -> value
        path, prev = [], x0
        for t in range(n):
            prev = table[t][op[:, t], prev, x[:, t + 1]]
            path.append(prev)
        path = torch.stack(path, 1)
        if method == "horacle":
            targets = z
        elif method == "hroot":
            targets = None
        else:
            want = F.one_hot(table, P).float() * (1 - smooth) + smooth / P  # the copy learns the experts' answers
            for _ in range(copy_steps):
                loss = -(want * F.log_softmax(phi, -1)).sum(-1).mean()
                popt.zero_grad()
                loss.backward()
                popt.step()
            ph = phi.detach()
            zs = [F.one_hot(x0, P).float().requires_grad_()]
            for t in range(n):
                lg = torch.einsum("bp,bpq->bq", zs[-1], ph[t][op[:, t], :, x[:, t + 1], :])
                if t == n - 1:
                    break
                p = lg.softmax(-1)
                nxt = (F.one_hot(path[:, t], P).float() + p - p.detach())  # forward: the real run's value
                nxt.retain_grad()
                zs.append(nxt)
            F.cross_entropy(lg, y, reduction="sum").backward()
            grads = [zs[t + 1].grad for t in range(n - 1)]
            targets = torch.stack([g.argmin(-1) for g in grads] + [y], 1)
            if "_w" in method:                    # accept a right answer: its steps keep their values
                right = path[:, -1] == y
                targets = torch.where(right[:, None], path, targets)
        prev = x0
        for t in range(n):
            if targets is None and t < n - 1:
                prev = path[:, t]
                continue
            tgt = y if targets is None else targets[:, t]
            idx = (op[:, t], prev, x[:, t + 1])
            met = torch.zeros((T.O, P, P), dtype=torch.bool)
            met[idx] = True
            votes[t][met] *= 1 - decay
            if "soft" in method and targets is not None and t < n - 1:   # spread the vote: softmax(-g / its spread)
                g = grads[t]
                w = (-(g - g.mean(-1, keepdim=True)) / (g.std(-1, keepdim=True) + 1e-12)).softmax(-1)
                votes[t].index_put_(idx, w, accumulate=True)
            else:
                votes[t].index_put_(idx + (tgt,), torch.ones(B), accumulate=True)
            prev = path[:, t]
        if step % every == 0 or step == updates:
            acc, _ = T.evaluate(logits(), n, 0, egen)
            curve.append((step, round(acc, 4)))
            if first is None and acc >= 0.9:
                first = step
    acc, per = T.evaluate(logits(), n, 0, egen)
    return {"method": method, "n": n, "seed": seed, "acc": round(acc, 4), "per_step": per, "first_0.9": first,
            "curve": curve, "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sweep8", action="store_true")
    ap.add_argument("--method", default="table")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--share", type=int, default=0)
    ap.add_argument("--tau", type=float, default=None, help="soft continuation (see q_table_soft); none: greedy")
    a = ap.parse_args()
    if a.sweep8:
        sweep8()
    elif a.sweep:
        sweep(a.share)
    else:
        print(json.dumps(run(a.method, a.n, a.seed, share=a.share, tau=a.tau)))
