"""Toy check of the recursive Dreamer's objective (2026-12-02; the critique: CRITIQUE_rdreamer.md).

The same chain as the registers, with the neural network taken out so that only credit assignment is left:
step t computes z_t ~ softmax(theta[op_t, z_t-1, x_t+1]) with z_-1 = x_0 (one table = the expert, shared by all steps
with --share 1); the answer is z_n-1; only the final answer is known (full length, no curriculum). Methods differ only
in which targets the table learns from (always local: a step's own logits against a target, no gradient through the
chain, except the references marg / st / reinforce):
  oracle     every step towards its true value (teacher forcing; uses the truth)
  root       only the last step towards the answer, from its greedy input
  tree       the author's objective solved exactly = a perfect Dreamer: the cheapest tree of cuts; accepting a segment
             a..b from start s with goal g costs -log p_b(g | greedy run of a..b-1 from s); a cut at t to value w costs
             nothing itself and splits into a..t (goal w) and t+1..b (start w); the accepted ends learn their goals
  greedy     the same objective searched as the first runs did: per segment the best single cut by its immediate cost
             (both parts accepted), then the parts again (the exhaustive arm, without depth limit)
  treeT      trees drawn with probability ~ exp(-cost / T) (soft decisions; --T, or annealed --T0 -> --T)
  viterbi    hard EM: the most probable full path that ends in the answer (every step paid); each step learns its value
  sample     stochastic EM: a full path drawn from p(path | x, answer); each step learns its value
  marg       exact marginal likelihood log p(answer | x) by gradient (the ideal differentiable reference)
  st         greedy run, straight-through one-hots, end error by gradient (our backprop arm)
  reinforce  sampled run, reward 1 if right, REINFORCE with a running baseline
  python toy_em.py --sweep          the table in the critique (CPU; a few seconds per run)
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

P, O = 7, 3
A_ = torch.arange(P)
TAB = torch.stack([(A_[:, None] + A_[None, :]) % P, (A_[:, None] - A_[None, :]) % P, (A_[:, None] * A_[None, :]) % P])
INF = float("inf")


def make_tasks(B, n, gen):
    x = torch.randint(0, P, (B, n + 1), generator=gen)
    op = torch.randint(0, O, (B, n), generator=gen)
    z = torch.zeros(B, n, dtype=torch.long)
    prev = x[:, 0]
    for t in range(n):
        prev = TAB[op[:, t], prev, x[:, t + 1]]
        z[:, t] = prev
    return x, op, z


def log_trans(theta, x, op, share):
    """(n, B, P_prev, P) log p_t(z | z_prev) of every step of every task."""
    n = op.shape[1]
    out = []
    for t in range(n):
        th = theta if share else theta[t]
        out.append(F.log_softmax(th[op[:, t], :, x[:, t + 1], :], -1))
    return torch.stack(out)


def greedy_path(lm, x0):
    n, B = lm.shape[:2]
    ar = torch.arange(B)
    z, path = x0, []
    for t in range(n):
        z = lm[t][ar, z].argmax(-1)
        path.append(z)
    return torch.stack(path, 1)


def path_loss(lm, x0, path, B):
    """Every step of a path learns its value from the path's previous value (local cross-entropy)."""
    ar = torch.arange(lm.shape[1])
    prev, tot = x0, 0.0
    for t in range(lm.shape[0]):
        tot = tot - lm[t][ar, prev, path[:, t]].sum()
        prev = path[:, t]
    return tot / B


# ============================================================================================ the author's objective
def accept_costs(lm):
    """A[a, b] (B, P_start, P_goal) = -log p_b(goal | greedy run of a..b-1 from start); inf for a > b."""
    n, B = lm.shape[:2]
    A = torch.full((n, n, B, P, P), INF)
    ar = torch.arange(B)[:, None]
    for a in range(n):
        cur = torch.arange(P)[None].expand(B, P)                    # value before step a
        for b in range(a, n):
            A[a, b] = -lm[b][ar, cur]                                # rows: start s -> its greedy value before b
            cur = lm[b][ar, cur].argmax(-1)
    return A


def opt_costs(A, T=0.0):
    """Cheapest tree cost of every segment (T = 0), or the soft minimum -T log sum exp(-cost / T) over trees."""
    n = A.shape[0]
    X = torch.full_like(A, INF)
    for ln in range(1, n + 1):
        for a in range(0, n - ln + 1):
            b = a + ln - 1
            opts = [A[a, b][..., None]]                              # (B, s, g, 1)
            for t in range(a, b):
                c = X[a, t][:, :, :, None] + X[t + 1, b][:, None, :, :]   # (B, s, w, g)
                opts.append(c.permute(0, 1, 3, 2))                   # (B, s, g, w)
            allc = torch.cat(opts, -1)
            X[a, b] = allc.min(-1).values if T <= 0 else -T * torch.logsumexp(-allc / T, -1)
    return X


def decide_tree(A, X, x0, y, gen, T=0.0, greedy_one_level=False):
    """Top-down over all tasks at once: each segment accepts or cuts (argmin, or a draw ~ exp(-cost / T)); children cost
    X (the optimum, or A for the one-level greedy search). Returns the accepted segments (task, a, b, s, g)."""
    n, _, B = A.shape[:3]
    task, a, b = torch.arange(B), torch.zeros(B, dtype=torch.long), torch.full((B,), n - 1)
    s, g = x0.clone(), y.clone()
    leaves = []
    C = A if greedy_one_level else X
    for _ in range(2 * n):
        if task.numel() == 0:
            break
        K = task.numel()
        opts = [A[a, b, task, s, g][:, None]]
        tt, ww = [torch.full((K, 1), -1)], [torch.full((K, 1), -1)]
        for t in range(n - 1):
            ok = (a <= t) & (t < b)
            w = torch.arange(P)[None].expand(K, P)
            ia, ib = a[:, None].expand(K, P), b[:, None].expand(K, P)
            it, it1 = torch.full((K, P), t), torch.full((K, P), t + 1)
            ik, is_, ig = task[:, None].expand(K, P), s[:, None].expand(K, P), g[:, None].expand(K, P)
            c = C[ia, it, ik, is_, w] + C[it1, ib, ik, w, ig]           # left part to w, right part from w
            c = torch.where(ok[:, None], c, torch.full_like(c, INF))
            opts.append(c)
            tt.append(torch.full((K, P), t))
            ww.append(w)
        allc, tt, ww = torch.cat(opts, 1), torch.cat(tt, 1), torch.cat(ww, 1)
        allc = torch.nan_to_num(allc, nan=INF)
        if T <= 0:
            j = allc.argmin(1)
        else:
            u = torch.rand(allc.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
            j = (-allc / T - torch.log(-torch.log(u))).argmax(1)
        ar = torch.arange(K)
        t_, w_ = tt[ar, j], ww[ar, j]
        acc = t_ < 0
        leaves.append((task[acc], a[acc], b[acc], s[acc], g[acc]))
        c_ = ~acc
        task = torch.cat([task[c_], task[c_]])
        a, b = torch.cat([a[c_], t_[c_] + 1]), torch.cat([t_[c_], b[c_]])
        s, g = torch.cat([s[c_], w_[c_]]), torch.cat([w_[c_], g[c_]])
    return [torch.cat([lf[i] for lf in leaves]) for i in range(5)]


def leaf_loss(lm, leaves, B):
    """Each accepted segment a..b teaches step b its goal from its greedy input (run from the segment's start)."""
    task, a, b, s, g = leaves
    tot = 0.0
    n = lm.shape[0]
    with torch.no_grad():
        u = s.clone()
        for t in range(n):                                           # greedy values before each b
            run = (t >= a) & (t < b)
            nxt = lm[t].detach()[task, u].argmax(-1)
            u = torch.where(run, nxt, u)
    for t in range(n):
        m = b == t
        if m.any():
            tot = tot - lm[t][task[m], u[m], g[m]].sum()
    return tot / B


def spine_sample(lm, x0, y, gen, T=1.0):
    """The author's recursion with forward disputes only and the two fixes: every step pays its own -log p (an accepted
    segment pays its greedy steps too), and the decision (accept, or cut at t to a value w that is not the greedy one,
    then the rest from w) is drawn ~ exp(-cost / T). Each path has exactly one such tree, so at T = 1 this is the exact
    draw from p(path | x, answer). Returns the drawn path (every step learns it, as in stochastic EM)."""
    n, B = lm.shape[:2]
    ar = torch.arange(B)[:, None]
    A = torch.full((n, n, B, P, P), INF)
    G = torch.zeros(n, n, B, P, dtype=torch.long)                   # greedy value at step t from start s at a
    for a in range(n):
        cur = torch.arange(P)[None].expand(B, P)
        paid = torch.zeros(B, P)
        for b in range(a, n):
            A[a, b] = paid[:, :, None] - lm[b][ar, cur]
            nxt = lm[b][ar, cur].argmax(-1)
            paid = paid - lm[b][ar, cur].max(-1).values
            G[a, b] = nxt
            cur = nxt
    X = torch.full((n + 1, B, P), INF)
    bi = torch.arange(B)
    for a in range(n - 1, -1, -1):
        opts = [A[a, n - 1][bi, :, y][:, :, None]]                  # (B, s, 1) accept to the end
        for t in range(a, n - 1):
            c = A[a, t] + X[t + 1][:, None, :]                      # (B, s, w)
            c = torch.where(torch.arange(P)[None, None] == G[a, t][:, :, None], torch.full_like(c, INF), c)
            opts.append(c)
        X[a] = -T * torch.logsumexp(-torch.cat(opts, -1) / T, -1)
    path = torch.zeros(B, n, dtype=torch.long)
    a_, s_ = torch.zeros(B, dtype=torch.long), x0.clone()
    done = torch.zeros(B, dtype=torch.bool)
    for a in range(n):
        m = (~done) & (a_ == a)
        if not m.any():
            continue
        idx = m.nonzero().squeeze(1)
        sv = s_[idx]
        opts = [A[a, n - 1][idx, sv, y[idx]][:, None]]
        meta = [(-1, -1)]
        for t in range(a, n - 1):
            c = A[a, t][idx, sv] + X[t + 1][idx]                    # (K, w)
            c = torch.where(torch.arange(P)[None] == G[a, t][idx, sv][:, None], torch.full_like(c, INF), c)
            opts.append(c)
            meta += [(t, w) for w in range(P)]
        allc = torch.cat(opts, 1)
        u = torch.rand(allc.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
        j = (-allc / T - torch.log(-torch.log(u))).argmax(1)
        for k, i in enumerate(idx.tolist()):
            t, w = meta[int(j[k])]
            s0 = int(sv[k])
            end = n - 1 if t < 0 else t
            for q in range(a, end):
                path[i, q] = G[a, q][i, s0]
            if t < 0:
                path[i, n - 1] = y[i]
                done[i] = True
            else:
                path[i, t] = w
                a_[i], s_[i] = t + 1, w
    return path


# ============================================================================================ EM and references
def viterbi(lm, x0, y):
    n, B = lm.shape[:2]
    ar = torch.arange(B)
    d = lm[0][ar, x0]
    back = []
    for t in range(1, n):
        c = d[:, :, None] + lm[t]
        d, bp = c.max(1)
        back.append(bp)
    z = y.clone()
    path = [z]
    for t in range(n - 1, 0, -1):
        z = back[t - 1][ar, z]
        path.append(z)
    return torch.stack(path[::-1], 1)


def posterior_sample(lm, x0, y, gen, T=1.0):
    n, B = lm.shape[:2]
    ar = torch.arange(B)
    al = [lm[0][ar, x0] / T]
    for t in range(1, n):
        al.append(torch.logsumexp(al[-1][:, :, None] + lm[t] / T, 1))
    z = y.clone()
    path = [z]
    for t in range(n - 1, 0, -1):
        lg = al[t - 1] + lm[t][ar, :, z] / T
        u = torch.rand(lg.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
        z = (lg - torch.log(-torch.log(u))).argmax(1)
        path.append(z)
    return torch.stack(path[::-1], 1)


def marg_loss(lm, x0, y, B):
    ar = torch.arange(lm.shape[1])
    la = lm[0][ar, x0]
    for t in range(1, lm.shape[0]):
        la = torch.logsumexp(la[:, :, None] + lm[t], 1)
    return -la[ar, y].sum() / B


def st_loss(theta, x, op, y, share):
    n, B = op.shape[1], op.shape[0]
    zs = F.one_hot(x[:, 0], P).float()
    lg = None
    for t in range(n):
        th = theta if share else theta[t]
        L = th[op[:, t], :, x[:, t + 1], :]                          # (B, P_prev, P) logits
        lg = torch.einsum("bp,bpq->bq", zs, L)
        p = lg.softmax(-1)
        zs = F.one_hot(lg.argmax(-1), P).float() + p - p.detach()
    return F.cross_entropy(lg, y)


def reinforce_loss(lm, x0, y, gen, base):
    n, B = lm.shape[:2]
    ar = torch.arange(B)
    z, lp = x0, 0.0
    for t in range(n):
        lg = lm[t][ar, z]
        u = torch.rand(lg.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
        z = (lg.detach() - torch.log(-torch.log(u))).argmax(1)
        lp = lp + lg[ar, z]
    R = (z == y).float()
    loss = -((R - base[0]) * lp).mean()
    base[0] = 0.9 * base[0] + 0.1 * float(R.mean())
    return loss


# ============================================================================================ run
def evaluate(theta, n, share, gen):
    x, op, z = make_tasks(4000, n, gen)
    with torch.no_grad():
        lm = log_trans(theta, x, op, share)
        path = greedy_path(lm, x[:, 0])
    return float((path[:, -1] == z[:, -1]).float().mean()), [round(float((path[:, t] == z[:, t]).float().mean()), 3) for t in range(n)]


class Proposal(torch.nn.Module):
    """A learned proposal of explanations (the Dreamer's job in the toy): q(z_t | step, z_t-1, all inputs, all ops,
    the answer), an MLP; it learns from the importance-weighted runs (reweighted wake-sleep's q update)."""

    def __init__(self, n, gen, h=128):
        super().__init__()
        self.n = n
        d = n + P + (n + 1) * P + n * O + P
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(),
                                       torch.nn.Linear(h, P))

    def forward(self, t, zp, x, op, y):
        R = zp.shape[0]
        f = torch.cat([F.one_hot(torch.full((R,), t), self.n).float(), F.one_hot(zp, P).float(),
                       F.one_hot(x, P).flatten(1).float(), F.one_hot(op, O).flatten(1).float(), F.one_hot(y, P).float()], 1)
        return F.log_softmax(self.net(f), -1)


def run(method, n, seed, updates=1500, B=256, lr=0.05, init=0.1, share=1, T=1.0, T0=None, every=100):
    gen = torch.Generator().manual_seed(seed)
    shape = (O, P, P, P) if share else (n, O, P, P, P)
    theta = (init * torch.randn(shape, generator=gen)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=lr)
    if method in ("isdream", "isdreamsleep"):
        torch.manual_seed(seed)
        prop = Proposal(n, gen)
        popt = torch.optim.Adam(prop.parameters(), lr=1e-3)
    egen = torch.Generator().manual_seed(1000 + seed)
    base = [0.0]
    curve, first = [], None
    for step in range(1, updates + 1):
        x, op, z = make_tasks(B, n, gen)
        y, x0 = z[:, -1], x[:, 0]
        lm = log_trans(theta, x, op, share)
        Tn = T if T0 is None else T0 * (T / T0) ** min(1.0, step / (0.8 * updates))
        if method == "oracle":
            loss = path_loss(lm, x0, z, B)
        elif method == "root":
            with torch.no_grad():
                gp = greedy_path(lm.detach(), x0)
            prev = x0 if n == 1 else gp[:, -2]
            loss = -lm[-1][torch.arange(B), prev, y].sum() / B
        elif method in ("tree", "greedy", "treeT"):
            with torch.no_grad():
                Ac = accept_costs(lm.detach())
                X = None if method == "greedy" else opt_costs(Ac, 0.0 if method == "tree" else Tn)
                leaves = decide_tree(Ac, X, x0, y, gen, 0.0 if method != "treeT" else Tn, method == "greedy")
            loss = leaf_loss(lm, leaves, B)
        elif method == "viterbi":
            with torch.no_grad():
                path = viterbi(lm.detach(), x0, y)
            loss = path_loss(lm, x0, path, B)
        elif method == "sample":
            with torch.no_grad():
                path = posterior_sample(lm.detach(), x0, y, gen, Tn)
            loss = path_loss(lm, x0, path, B)
        elif method == "sampleK":                  # stochastic EM with 16 drawn paths per task (less variance)
            with torch.no_grad():
                K = 16
                lmK = lm.detach().repeat_interleave(K, 1)
                path = posterior_sample(lmK, x0.repeat_interleave(K), y.repeat_interleave(K), gen, Tn)
            loss = path_loss(lm.repeat_interleave(K, 1), x0.repeat_interleave(K), path, B * K)
        elif method == "softem":                   # exact soft EM: each step learns its posterior pair marginals, locally
            with torch.no_grad():
                L = lm.detach()
                ar = torch.arange(B)
                al = [L[0][ar, x0]]
                for t in range(1, n):
                    al.append(torch.logsumexp(al[-1][:, :, None] + L[t], 1))
                be = [None] * n
                be[n - 1] = torch.full((B, P), -INF)
                be[n - 1][ar, y] = 0.0
                for t in range(n - 1, 0, -1):
                    be[t - 1] = torch.logsumexp(L[t] + be[t][:, None, :], 2)
                logZ = al[n - 1][ar, y]
                q0 = (al[0] + be[0] - logZ[:, None]).exp()                         # (B, P): step 0's value
                qs = [((al[t - 1][:, :, None] + L[t] + be[t][:, None, :]) - logZ[:, None, None]).exp() for t in range(1, n)]
            loss = -(q0 * lm[0][ar, x0]).sum()
            for t in range(1, n):
                loss = loss - (qs[t - 1] * lm[t]).sum()
            loss = loss / B
        elif method in ("isprior", "isedit"):         # importance-weighted EM without exact inference:
            with torch.no_grad():                         # K runs per task drawn from a proposal, weighted by
                K = 16                                    # p(path, answer) / q(path), normalised per task
                L = lm.detach().repeat_interleave(K, 1)
                xx, yy = x0.repeat_interleave(K), y.repeat_interleave(K)
                arK = torch.arange(B * K)
                z, logw, cols = xx, torch.zeros(B * K), []
                for t in range(n - 1):
                    lg = L[t][arK, z]                                         # the system's own log p
                    if method == "isprior":                                   # proposal = the system itself
                        q = lg
                    else:                                                     # untrained Dreamer: keep the
                        g = F.one_hot(lg.argmax(-1), P).float()               # system's greedy choice w.p. 0.5,
                        q = torch.log(0.5 * g + 0.5 / P)                      # else a uniform edit
                    u = torch.rand(lg.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
                    nz = (q - torch.log(-torch.log(u))).argmax(-1)
                    logw = logw + lg[arK, nz] - q[arK, nz]
                    cols.append(nz)
                    z = nz
                logw = logw + L[n - 1][arK, z, yy]                            # the last step must say the answer
                cols.append(yy)
                w = torch.softmax(logw.view(B, K), 1).flatten()
                path = torch.stack(cols, 1)
            lmK = lm.repeat_interleave(K, 1)
            prev, tot = xx, 0.0
            for t in range(n):
                tot = tot - (w * lmK[t][arK, prev, path[:, t]]).sum()
                prev = path[:, t]
            loss = tot / B
        elif method == "isdreamsleep":              # the proposal learns from dreams: the system runs freely
            with torch.no_grad():                    # (sampled), its own answer y' is known, so the whole run is an
                Ld = lm.detach()                     # exact example of 'which run leads to y''
                Bd = 4 * B
                xd, opd = x.repeat(4, 1), op.repeat(4, 1)
                Lr = Ld.repeat(1, 4, 1, 1)
                ard = torch.arange(Bd)
                z, zs = xd[:, 0], []
                for t in range(n):
                    lg = Lr[t][ard, z]
                    u = torch.rand(lg.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
                    z = (lg - torch.log(-torch.log(u))).argmax(-1)
                    zs.append(z)
                yd = zs[-1]
            prev, sl = xd[:, 0], 0.0
            for t in range(n - 1):
                sl = sl - prop(t, prev, xd, opd, yd)[ard, zs[t]].mean()
                prev = zs[t]
            popt.zero_grad()
            sl.backward()
            popt.step()
            K = 16                                   # then the wake phase as in isdream, without its own q update
            L = lm.detach().repeat_interleave(K, 1)
            xx, yy = x0.repeat_interleave(K), y.repeat_interleave(K)
            xK, opK = x.repeat_interleave(K, 0), op.repeat_interleave(K, 0)
            arK = torch.arange(B * K)
            with torch.no_grad():
                z, logw, cols = xx, torch.zeros(B * K), []
                for t in range(n - 1):
                    lg = L[t][arK, z]
                    q = torch.logaddexp(prop(t, z, xK, opK, yy) + math.log(0.5), lg + math.log(0.5))
                    u = torch.rand(lg.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
                    nz = (q - torch.log(-torch.log(u))).argmax(-1)
                    logw = logw + lg[arK, nz] - q[arK, nz]
                    cols.append(nz)
                    z = nz
                logw = logw + L[n - 1][arK, z, yy]
                w = torch.softmax(logw.view(B, K), 1).flatten()
                cols.append(yy)
                path = torch.stack(cols, 1)
            lmK = lm.repeat_interleave(K, 1)
            prev, tot = xx, 0.0
            for t in range(n):
                tot = tot - (w * lmK[t][arK, prev, path[:, t]]).sum()
                prev = path[:, t]
            loss = tot / B
        elif method == "isdream":                   # importance-weighted EM with the learned proposal (mixed with
            K = 16                                   # the system's own distribution, so it can never go blind)
            L = lm.detach().repeat_interleave(K, 1)
            xx, yy = x0.repeat_interleave(K), y.repeat_interleave(K)
            xK, opK = x.repeat_interleave(K, 0), op.repeat_interleave(K, 0)
            arK = torch.arange(B * K)
            z, logw, cols, lq = xx, torch.zeros(B * K), [], []
            for t in range(n - 1):
                lg = L[t][arK, z]
                qp = prop(t, z, xK, opK, yy)
                with torch.no_grad():
                    q = torch.logaddexp(qp.detach() + math.log(0.5), lg + math.log(0.5))
                    u = torch.rand(lg.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
                    nz = (q - torch.log(-torch.log(u))).argmax(-1)
                    logw = logw + lg[arK, nz] - q[arK, nz]
                lq.append(qp[arK, nz])
                cols.append(nz)
                z = nz
            with torch.no_grad():
                logw = logw + L[n - 1][arK, z, yy]
                w = torch.softmax(logw.view(B, K), 1).flatten()
            cols.append(yy)
            path = torch.stack(cols, 1)
            ploss = -(w * torch.stack(lq, 1).sum(1)).sum() / B                 # the proposal learns the weighted runs
            popt.zero_grad()
            ploss.backward()
            popt.step()
            lmK = lm.repeat_interleave(K, 1)
            prev, tot = xx, 0.0
            for t in range(n):
                tot = tot - (w * lmK[t][arK, prev, path[:, t]]).sum()
                prev = path[:, t]
            loss = tot / B
        elif method == "spine":
            with torch.no_grad():
                path = spine_sample(lm.detach(), x0, y, gen, Tn)
            loss = path_loss(lm, x0, path, B)
        elif method == "marg":
            loss = marg_loss(lm, x0, y, B)
        elif method == "st":
            loss = st_loss(theta, x, op, y, share)
        elif method == "reinforce":
            loss = reinforce_loss(lm, x0, y, gen, base)
        else:
            raise SystemExit(method)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0 or step == updates:
            acc, steps = evaluate(theta.detach(), n, share, egen)
            curve.append((step, round(acc, 3)))
            if first is None and acc >= 0.9:
                first = step
    acc, steps = evaluate(theta.detach(), n, share, egen)
    return {"method": method, "n": n, "seed": seed, "acc": round(acc, 3), "step_acc": steps, "first_0.9": first,
            "curve": curve}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="tree")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--init", type=float, default=0.1)
    p.add_argument("--share", type=int, default=1)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--T0", type=float, default=None)
    p.add_argument("--sweep", default="")
    a = p.parse_args()
    torch.set_num_threads(1)
    if not a.sweep:
        t0 = time.time()
        r = run(a.method, a.n, a.seed, a.updates, init=a.init, share=a.share, T=a.T, T0=a.T0)
        r["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(r))
        return
    if a.sweep == "tree3":
        sweep_tree3()
        return
    if a.sweep == "and":
        for sd in (0, 1, 2):
            print(json.dumps(and_demo(sd)))
        return
    sweep(a.sweep)


SWEEPS = {
    # name: (share, init, [(label, method, T, T0)], lengths, seeds, updates)
    "main": (0, 0.1, [("oracle", "oracle", 1.0, None), ("root", "root", 1.0, None), ("tree", "tree", 1.0, None),
                      ("greedy", "greedy", 1.0, None), ("treeT1", "treeT", 1.0, None), ("treeT0.5", "treeT", 0.5, None),
                      ("treeT3to0.3", "treeT", 0.3, 3.0), ("viterbi", "viterbi", 1.0, None), ("sample", "sample", 1.0, None),
                      ("sample3to1", "sample", 1.0, 3.0), ("marg", "marg", 1.0, None), ("st", "st", 1.0, None),
                      ("reinforce", "reinforce", 1.0, None)], [2, 3, 5], [0, 1, 2], 1500),
    "shared": (1, 0.1, [("root", "root", 1.0, None), ("tree", "tree", 1.0, None), ("treeT1", "treeT", 1.0, None),
                        ("viterbi", "viterbi", 1.0, None), ("sample", "sample", 1.0, None), ("marg", "marg", 1.0, None),
                        ("st", "st", 1.0, None), ("reinforce", "reinforce", 1.0, None)], [3, 5], [0, 1, 2], 1500),
    "isw": (0, 0.1, [("isprior16", "isprior", 1.0, None), ("isedit16", "isedit", 1.0, None)], [3, 5], [0, 1, 2], 1500),
    "isdream": (0, 0.1, [("isdream16", "isdream", 1.0, None)], [3, 5], [0, 1, 2], 1500),
    "sleep": (0, 0.1, [("isdreamsleep16", "isdreamsleep", 1.0, None)], [3, 5], [0, 1, 2], 1500),
    "isdream_long": (0, 0.1, [("isdream16", "isdream", 1.0, None), ("isprior16", "isprior", 1.0, None)], [5], [0, 1, 2], 5000),
    "variance": (0, 0.1, [("sampleK16", "sampleK", 1.0, None), ("softem", "softem", 1.0, None)], [3, 5], [0, 1, 2], 1500),
    "spine": (0, 0.1, [("spine", "spine", 1.0, None)], [2, 3, 5], [0, 1, 2], 1500),
    "long5": (0, 0.1, [("treeT1", "treeT", 1.0, None), ("sample", "sample", 1.0, None), ("marg", "marg", 1.0, None),
                       ("st", "st", 1.0, None)], [5], [0, 1, 2], 5000),
    "init1": (0, 1.0, [("root", "root", 1.0, None), ("tree", "tree", 1.0, None), ("treeT1", "treeT", 1.0, None),
                       ("viterbi", "viterbi", 1.0, None), ("sample", "sample", 1.0, None), ("st", "st", 1.0, None)],
              [3, 5], [0, 1, 2], 1500),
}


def sweep(name):
    from pathlib import Path
    share, init, methods, lengths, seeds, updates = SWEEPS[name]
    out = Path("runs/exp13_toy_credit")
    out.mkdir(parents=True, exist_ok=True)
    res, t0 = [], time.time()
    for n in lengths:
        for label, m, T, T0 in methods:
            rs = []
            for sd in seeds:
                r = run(m, n, sd, updates, init=init, share=share, T=T, T0=T0)
                r["label"] = label
                rs.append(r)
                res.append(r)
            acc = [r["acc"] for r in rs]
            first = [r["first_0.9"] for r in rs]
            mid = [r["step_acc"][:-1] for r in rs]
            print(f"{name} n={n} {label:12s} acc {sum(acc) / len(acc):.3f} {acc} first>=0.9 {first} inner steps vs truth {mid} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            (out / f"{name}.json").write_text(json.dumps(res))



# ============================================================================================ tree3: the 'and' case
def tree3_tasks(B, gen):
    x = torch.randint(0, P, (B, 4), generator=gen)
    op = torch.randint(0, O, (B, 3), generator=gen)
    z0, z1 = TAB[op[:, 0], x[:, 0], x[:, 1]], TAB[op[:, 1], x[:, 2], x[:, 3]]
    return x, op, z0, z1, TAB[op[:, 2], z0, z1]


def tree3_logp(th, x, op):
    """Step 0: z0 from (x0, x1); step 1: z1 from (x2, x3); step 2: the answer from (z0, z1). Per-step tables."""
    lp0 = F.log_softmax(th[0][op[:, 0], x[:, 0], x[:, 1]], -1)                  # (B, P)
    lp1 = F.log_softmax(th[1][op[:, 1], x[:, 2], x[:, 3]], -1)
    lp2 = F.log_softmax(th[2][op[:, 2]], -1)                                    # (B, P_z0, P_z1, P_y)
    return lp0, lp1, lp2


def tree3_costs(lp0, lp1, lp2, y):
    """The author's cost of every explanation (w0, w1): an edited cell pays its producer's -log p, an unedited one
    (the greedy value) pays nothing; the answer step pays -log p(y | w0, w1). Also the greedy values."""
    B = y.shape[0]
    ar = torch.arange(B)
    g0, g1 = lp0.argmax(-1), lp1.argmax(-1)
    e0 = torch.where(torch.arange(P)[None] == g0[:, None], torch.zeros_like(lp0), -lp0)   # (B, w0)
    e1 = torch.where(torch.arange(P)[None] == g1[:, None], torch.zeros_like(lp1), -lp1)
    end = -lp2[ar, :, :, y]                                                     # (B, w0, w1)
    return e0[:, :, None] + e1[:, None, :] + end, g0, g1


def tree3_choice(C, g0, g1, method, gen, T=1.0):
    """Explanation chosen per task: exact (argmin), greedy (one cut at a time, each kept only if it pays at once, as
    the recursion with immediate costs: an edit of z0 first, then z1 inside the right part, or z1 alone), soft
    (drawn ~ exp(-cost / T))."""
    B = C.shape[0]
    ar = torch.arange(B)
    flat = C.flatten(1)
    if method == "exact":
        j = flat.argmin(1)
        return j // P, j % P
    if method == "soft":
        u = torch.rand(flat.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
        j = (-flat / T - torch.log(-torch.log(u))).argmax(1)
        return j // P, j % P
    root = C[ar, g0, g1]
    c0, w0 = C[ar, :, g1].min(1)                                                # edit z0 alone
    c1, w1 = C[ar, g0, :].min(1)                                                # edit z1 alone
    pick0 = (c0 < root) & (c0 <= c1)
    pick1 = (c1 < root) & ~pick0
    a0 = torch.where(pick0, w0, g0)
    a1 = torch.where(pick1, w1, g1)
    c01, w1b = C[ar, a0, :].min(1)                                              # then z1 inside the right part
    more = pick0 & (c01 < c0)
    return a0, torch.where(more, w1b, a1)


def shapley_blame(C, g0, g1):
    """Players = the two cells, v(S) = the best cost when only the cells in S may be edited (others greedy). Returns
    each cell's Shapley share of the gain, the gains of editing one cell alone, and of both."""
    B = C.shape[0]
    ar = torch.arange(B)
    v0 = C[ar, g0, g1]
    v_0 = C[ar, :, g1].min(1).values
    v_1 = C[ar, g0, :].min(1).values
    v01 = C.flatten(1).min(1).values
    phi0 = 0.5 * ((v0 - v_0) + (v_1 - v01))
    phi1 = 0.5 * ((v0 - v_1) + (v_0 - v01))
    return phi0, phi1, v0 - v_0, v0 - v_1, v0 - v01


def run_tree3(method, seed, updates=1500, B=256, lr=0.05, init=0.1, T=1.0, every=100):
    gen = torch.Generator().manual_seed(seed)
    th = (init * torch.randn(3, O, P, P, P, generator=gen)).requires_grad_()
    opt = torch.optim.Adam([th], lr=lr)
    egen = torch.Generator().manual_seed(2000 + seed)
    curve, first, blame = [], None, []
    for step in range(1, updates + 1):
        x, op, z0, z1, y = tree3_tasks(B, gen)
        lp0, lp1, lp2 = tree3_logp(th, x, op)
        ar = torch.arange(B)
        if method in ("root", "exact", "greedy", "soft"):
            with torch.no_grad():
                C, g0, g1 = tree3_costs(lp0.detach(), lp1.detach(), lp2.detach(), y)
                if step % every == 0:
                    wrong2 = (g0 != z0) & (g1 != z1)                            # both leaves wrong: the 'and' case
                    if wrong2.any():
                        p0, p1, s0, s1, s01 = shapley_blame(C[wrong2], g0[wrong2], g1[wrong2])
                        blame.append({"step": step, "both_wrong": float(wrong2.float().mean()),
                                      "single_edit_pays": float(((s0 > 0) | (s1 > 0)).float().mean()),
                                      "pair_pays": float((s01 > 0).float().mean()),
                                      "shapley_both_positive": float(((p0 > 0) & (p1 > 0)).float().mean())})
                if method == "root":
                    a0, a1 = g0, g1
                else:
                    a0, a1 = tree3_choice(C, g0, g1, method, gen, T)
            loss = -(lp2[ar, a0, a1, y]).sum()
            loss = loss - torch.where(a0 != g0, lp0[ar, a0], torch.zeros_like(y, dtype=lp0.dtype)).sum()
            loss = loss - torch.where(a1 != g1, lp1[ar, a1], torch.zeros_like(y, dtype=lp1.dtype)).sum()
            loss = loss / B
        elif method == "shap":                    # Shapley-weighted credit between the two cells: each cell's best
            with torch.no_grad():                 # explanation (that cell edited alone) learns with weight phi+ / sum
                C, g0, g1 = tree3_costs(lp0.detach(), lp1.detach(), lp2.detach(), y)
                p0, p1, _, _, _ = shapley_blame(C, g0, g1)
                w0 = C[ar, :, g1].argmin(1)
                w1 = C[ar, g0, :].argmin(1)
                q0, q1 = p0.clamp(min=0), p1.clamp(min=0)
                z_ = (q0 + q1).clamp(min=1e-9)
                k0 = torch.where(q0 + q1 > 0, q0 / z_, torch.zeros_like(q0))
                k1 = torch.where(q0 + q1 > 0, q1 / z_, torch.zeros_like(q1))
                kr = 1 - k0 - k1                  # no positive credit: accept (the answer step learns from greedy inputs)
            l0 = -(lp2[ar, w0, g1, y] + torch.where(w0 != g0, lp0[ar, w0], torch.zeros_like(lp0[:, 0])))
            l1 = -(lp2[ar, g0, w1, y] + torch.where(w1 != g1, lp1[ar, w1], torch.zeros_like(lp1[:, 0])))
            lr_ = -lp2[ar, g0, g1, y]
            loss = (k0 * l0 + k1 * l1 + kr * lr_).sum() / B
        elif method == "oracle":
            loss = -(lp0[ar, z0] + lp1[ar, z1] + lp2[ar, z0, z1, y]).sum() / B
        elif method == "sample":                                                # stochastic EM: exact posterior over (z0, z1)
            with torch.no_grad():
                jl = (lp0[:, :, None] + lp1[:, None, :] + lp2[ar, :, :, y]).flatten(1)
                u = torch.rand(jl.shape, generator=gen).clamp(1e-9, 1 - 1e-9)
                j = (jl - torch.log(-torch.log(u))).argmax(1)
            a0, a1 = j // P, j % P
            loss = -(lp0[ar, a0] + lp1[ar, a1] + lp2[ar, a0, a1, y]).sum() / B
        elif method == "st":
            p0, p1 = lp0.exp(), lp1.exp()
            h0 = F.one_hot(p0.argmax(-1), P).float() + p0 - p0.detach()
            h1 = F.one_hot(p1.argmax(-1), P).float() + p1 - p1.detach()
            lg = torch.einsum("ba,bc,bacy->by", h0, h1, th[2][op[:, 2]])
            loss = F.cross_entropy(lg, y)
        else:
            raise SystemExit(method)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0 or step == updates:
            with torch.no_grad():
                xe, ope, ze0, ze1, ye = tree3_tasks(4000, egen)
                q0, q1, q2 = tree3_logp(th, xe, ope)
                g0e, g1e = q0.argmax(-1), q1.argmax(-1)
                acc = float((q2[torch.arange(4000), g0e, g1e].argmax(-1) == ye).float().mean())
            curve.append((step, round(acc, 3)))
            if first is None and acc >= 0.9:
                first = step
    return {"method": method, "seed": seed, "acc": curve[-1][1], "first_0.9": first, "curve": curve, "blame": blame}


def sweep_tree3():
    from pathlib import Path
    out = Path("runs/exp13_toy_credit")
    out.mkdir(parents=True, exist_ok=True)
    res, t0 = [], time.time()
    for label, m, T in (("oracle", "oracle", 1.0), ("root", "root", 1.0), ("exact", "exact", 1.0), ("greedy", "greedy", 1.0),
                        ("soft1", "soft", 1.0), ("soft0.5", "soft", 0.5), ("shap", "shap", 1.0), ("sample", "sample", 1.0),
                        ("st", "st", 1.0)):
        rs = [run_tree3(m, sd, T=T) for sd in (0, 1, 2)]
        for r in rs:
            r["label"] = label
        res += rs
        acc = [r["acc"] for r in rs]
        bl = [r["blame"][-1] if r["blame"] else None for r in rs]
        print(f"tree3 {label:8s} acc {sum(acc) / len(acc):.3f} {acc} first>=0.9 {[r['first_0.9'] for r in rs]} "
              f"last 'and' stats {bl} ({time.time() - t0:.0f}s)", flush=True)
        (out / "tree3.json").write_text(json.dumps(res))


def and_demo(seed=0, B=20000):
    """A trained answer step (the true table, confident) and confidently wrong leaves: on tasks where both leaves are
    wrong, how often does editing one leaf pay, editing both pay, and does Shapley blame both."""
    gen = torch.Generator().manual_seed(seed)
    th = torch.randn(3, O, P, P, P, generator=gen) * 2.0                        # leaves: random confident tables
    th[2] = -5.0
    oo, aa, bb = torch.meshgrid(torch.arange(O), torch.arange(P), torch.arange(P), indexing="ij")
    th[2][oo, aa, bb, TAB[oo, aa, bb]] = 5.0                                    # the answer step is right
    x, op, z0, z1, y = tree3_tasks(B, gen)
    lp0, lp1, lp2 = tree3_logp(th, x, op)
    C, g0, g1 = tree3_costs(lp0, lp1, lp2, y)
    both = (g0 != z0) & (g1 != z1)
    p0, p1, s0, s1, s01 = shapley_blame(C[both], g0[both], g1[both])
    ex0, ex1 = tree3_choice(C[both], g0[both], g1[both], "exact", gen)
    gr0, gr1 = tree3_choice(C[both], g0[both], g1[both], "greedy", gen)
    fix = lambda a0, a1, m: float(((a0 == z0[m]) & (a1 == z1[m])).float().mean())
    return {"tasks with both leaves wrong": round(float(both.float().mean()), 3),
            "one-leaf edit pays": round(float(((s0 > 0) | (s1 > 0)).float().mean()), 3),
            "two-leaf edit pays": round(float((s01 > 0).float().mean()), 3),
            "Shapley blames both leaves": round(float(((p0 > 0) & (p1 > 0)).float().mean()), 3),
            "exact search fixes both": round(fix(ex0, ex1, both), 3),
            "greedy (one edit at a time) fixes both": round(fix(gr0, gr1, both), 3)}


if __name__ == "__main__":
    main()
