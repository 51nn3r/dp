"""Cells: a register testbed for the author's design (2026-11-30). Hypotheses H1-H10 and the queue: NOTES_cells.md.

The state is a set of K cells; a cell holds (value, tag): a value mod P (or EMPTY) and a tag naming what it holds (an
input, a node of the program, or nothing). A task is a program over the input cells: a chain
y = (((x0 op1 x1) op2 x2) op3 x3) ... or a balanced tree; ops are tables P x P -> P (add, sub, mul mod P; more ops are
random tables). Every step computes one node: the MoE (a router picking one expert, top-1) reads the node's operation
and its two arguments (found in the cells by their tags) and gives a value; the writer picks the cell that receives
(value, tag of the node) - overwriting whatever was there. Success: the last node's value is the true one.

The author's rule: an action's result is valued only in its own frame - by the Shapley value of the cell it wrote for a
value function V of the state (players = cells; an absent cell is EMPTY (--mask empty) or holds a random value
(--mask random)); experts and router learn from these values (cross-entropy towards softmax(score / tau) over the
candidates), not by RL and without a differentiable path through the chain; where to write is learned by maximising
V. Scores of a candidate output (--score): phi = Shapley value of the written cell, vmax = V of the whole next state.
V (--V): end = learned P(success | state) (labels: success of the episode); bn = learned Bayesian-network V: a verifier
g(op, a, b, v) per written node, V = product of g over written nodes x rho^unwritten (trained on success: the product
must predict it; probabilities flow back to the nodes); glob = oracle "can still succeed if the rest is done right";
loc = oracle "every written node agrees with its arguments' current values" (local consistency) and the rest is still
possible. Arms that are not the author's rule: rl (REINFORCE on success, group baseline), backprop (soft cells, cross-
entropy of the final node; experts only), supervised (experts: the true op of the actual arguments), random, oracle.

Experiments (--exp):
  diag     H1 H2 H3 H9: a noisy oracle system (each step wrong with chance --eps, a random write with chance --eps_w)
           makes data; V end / bn / node (per node) learn on it; on test episodes: AUC of V, Shapley over cells vs
           the true wrong cells, credit of locally right steps in failed episodes, influence graph vs the program DAG
  router   H4: experts are fixed tables (O right ones at shuffled places, O broken); the router learns
  experts  H5 H10: oracle router and writer; experts learn (chain: curriculum on the number of nodes)
  write    H6: oracle router and experts; the writer learns (tight cells: overwriting matters)
  full     H7: router, experts, writer and V all learn (curriculum on chains)
  moe      H8: O random-table ops, E experts; router and experts learn, oracle writer
  python cells.py --check                 CPU, seconds: Shapley vs brute force, oracles, every experiment for a few steps
  python cells.py --summary runs/cells    tables over finished runs
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from runlog import Log, code_version


# ------------------------------------------------------------------------------------------------------ world
class World:
    def __init__(self, P: int, O: int, program: str, N: int, scratch: int, device, seed: int = 12345):
        self.P, self.O, self.program, self.N, self.device = P, O, program, N, device
        if program == "tree" and (N + 1) & N:
            raise SystemExit("tree: N must be 2^d - 1")
        self.n_in = N + 1                     # chain: N + 1 inputs; full binary tree: leaves = nodes + 1
        self.K = self.n_in + scratch
        self.NT = self.n_in + N + 1           # tags: inputs, nodes, none
        self.none = self.NT - 1
        self.EMPTY = P
        g = torch.Generator().manual_seed(seed)
        a = torch.arange(P)
        base = [(a[:, None] + a[None, :]) % P, (a[:, None] - a[None, :]) % P, (a[:, None] * a[None, :]) % P]
        tables = base[:min(O, 3)] + [torch.randint(0, P, (P, P), generator=g) for _ in range(max(0, O - 3))]
        self.table = torch.stack(tables).to(device)          # (O, P, P)
        refs = []
        if program == "chain":
            refs.append((0, 1))
            for k in range(1, N):
                refs.append((self.n_in + k - 1, k + 1))
        else:
            level = list(range(self.n_in))
            k = 0
            while len(level) > 1:
                nxt = []
                for i in range(0, len(level), 2):
                    refs.append((level[i], level[i + 1]))
                    nxt.append(self.n_in + k)
                    k += 1
                level = nxt
        self.refs = torch.tensor(refs, device=device)        # (N, 2) tag ids of the arguments
        # tags each later node still needs: needed[t] = tags read by nodes t+1.. (for the oracle writer)
        self.needed_after = [set(self.refs[t + 1:].flatten().tolist()) for t in range(N)]

    def tasks(self, B: int, gen, n_act: int, ops=None):
        """Inputs, ops (O = inactive beyond n_act), true node values, the start cells."""
        dev = self.device
        x = torch.randint(0, self.P, (B, self.n_in), generator=gen, device=dev)
        op = torch.randint(0, self.O, (B, self.N), generator=gen, device=dev) if ops is None else ops
        op = torch.where(torch.arange(self.N, device=dev)[None] < n_act, op, torch.full_like(op, self.O))
        vals = torch.cat([x, torch.zeros(B, self.N, dtype=torch.long, device=dev)], 1)
        for k in range(self.N):
            a, b = self.refs[k]
            o = op[:, k].clamp(max=self.O - 1)
            vals[:, self.n_in + k] = self.table[o, vals[:, a], vals[:, b]]
        truth = vals[:, self.n_in:]
        val = torch.full((B, self.K), self.EMPTY, dtype=torch.long, device=dev)
        tag = torch.full((B, self.K), self.none, dtype=torch.long, device=dev)
        val[:, :self.n_in] = x
        tag[:, :self.n_in] = torch.arange(self.n_in, device=dev)
        return {"op": op, "truth": truth, "val": val, "tag": tag, "n_act": n_act}


def lookup(W, val, tag, ids):
    """val, tag (R, K); ids (R, M) tags -> (R, M) the value of the cell with that tag, EMPTY if none."""
    m = tag[:, :, None] == ids[:, None, :]
    v = val.gather(1, m.float().argmax(1))
    return torch.where(m.any(1), v, torch.full_like(v, W.EMPTY))


def features(W, val, tag, op, t):
    """State -> vector for V and the writer: per node (op, argument values, node value), step, per cell its tag."""
    R = val.shape[0]
    nodes = (W.n_in + torch.arange(W.N, device=val.device))[None].expand(R, -1)
    nv = lookup(W, val, tag, nodes)
    av = lookup(W, val, tag, W.refs.flatten()[None].expand(R, -1)).view(R, W.N, 2)
    P1 = W.P + 1
    per_node = torch.cat([F.one_hot(op, W.O + 1), F.one_hot(av[..., 0], P1), F.one_hot(av[..., 1], P1),
                          F.one_hot(nv, P1)], -1).flatten(1)
    return torch.cat([per_node, F.one_hot(t.clamp(max=W.N), W.N + 1), F.one_hot(tag, W.NT).flatten(1),
                      (val == W.EMPTY).float()], -1).float()


def feature_dim(W):
    return W.N * (W.O + 1 + 3 * (W.P + 1)) + (W.N + 1) + W.K * W.NT + W.K


def step_input(W, val, tag, op, k):
    """Input of the MoE at node k (R,): op one-hot and the two argument values one-hot (EMPTY if missing)."""
    R = val.shape[0]
    a = lookup(W, val, tag, W.refs[k])
    o = op.gather(1, k[:, None]).squeeze(1)
    x = torch.cat([F.one_hot(o, W.O + 1), F.one_hot(a[:, 0], W.P + 1), F.one_hot(a[:, 1], W.P + 1)], -1).float()
    return x, o, a


def local_value(W, o, a):
    """The value op o gives on the arguments a (R, 2); EMPTY if an argument is missing or the node is inactive."""
    ok = (a < W.P).all(1) & (o < W.O)
    v = W.table[o.clamp(max=W.O - 1), a[:, 0].clamp(max=W.P - 1), a[:, 1].clamp(max=W.P - 1)]
    return torch.where(ok, v, torch.full_like(v, W.EMPTY))


def oracle_write(W, val, tag, k: int):
    """First empty cell; else the first cell holding nothing a later node reads, preferring one that is not the
    node's own argument (so a verifier can still check the node; fixed 2026-11-30: before, chain5 nodes 3-4 and
    tree roots overwrote their own argument); cell 0 if none (a failure)."""
    need = torch.tensor(sorted(W.needed_after[k]) or [-1], device=val.device)
    empty = val == W.EMPTY
    busy = (tag[:, :, None] == need[None, None]).any(-1) & ~empty
    own = (tag[:, :, None] == W.refs[k][None, None]).any(-1) & ~empty
    rank = 4 * empty.float() + 2 * (~busy).float() + (~own).float()
    return torch.where(rank.max(1).values > 0, rank.argmax(1), torch.zeros_like(rank[:, 0], dtype=torch.long))


# ---------------------------------------------------------------------------------------------------- values
def v_glob(W, val, tag, op, truth):
    """Oracle: 1 if the final node can still be right when the rest is done right."""
    R = val.shape[0]
    present = lookup(W, val, tag, torch.arange(W.n_in, device=val.device)[None].expand(R, -1)) < W.P
    ok = [present[:, i] for i in range(W.n_in)]
    last = None
    for k in range(W.N):
        active = op[:, k] < W.O
        nv = lookup(W, val, tag, torch.full((R, 1), W.n_in + k, device=val.device)).squeeze(1)
        a, b = W.refs[k].tolist()
        ok_k = torch.where(nv < W.P, nv == truth[:, k], ok[a] & ok[b])
        ok.append(ok_k)
        last = torch.where(active, ok_k, last) if last is not None else ok_k
    return last.float()


def v_loc(W, val, tag, op, truth=None):
    """Oracle, local: every written node agrees with its arguments' current values (missing arguments: not
    checkable, counted as agreeing) and the final node is still possible."""
    R = val.shape[0]
    present = lookup(W, val, tag, torch.arange(W.n_in, device=val.device)[None].expand(R, -1)) < W.P
    avail = [present[:, i] for i in range(W.n_in)]
    cons = torch.ones(R, dtype=torch.bool, device=val.device)
    last = None
    for k in range(W.N):
        active = op[:, k] < W.O
        nv = lookup(W, val, tag, torch.full((R, 1), W.n_in + k, device=val.device)).squeeze(1)
        av = lookup(W, val, tag, W.refs[k][None].expand(R, -1))
        want = local_value(W, op[:, k], av)
        checkable = (av < W.P).all(1)
        agree = (nv == want) | ~checkable
        written = nv < W.P
        cons = cons & (~(written & active) | agree)
        a, b = W.refs[k].tolist()
        av_k = written | (avail[a] & avail[b])
        avail.append(av_k)
        last = torch.where(active, av_k, last) if last is not None else av_k
    return (cons & last).float()


class VEnd(nn.Module):
    """Learned P(success | state)."""

    def __init__(self, W, width=256, outputs=1):
        super().__init__()
        self.W = W
        self.net = nn.Sequential(nn.Linear(feature_dim(W), width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, outputs))

    def logits(self, val, tag, op, t):
        return self.net(features(self.W, val, tag, op, t))

    def forward(self, val, tag, op, t, truth=None):
        return torch.sigmoid(self.logits(val, tag, op, t)).squeeze(-1)


class VBN(nn.Module):
    """Learned Bayesian-network V: verifier g(op, a, b, v) per written node; unwritten active nodes: rho."""

    def __init__(self, W, width=128):
        super().__init__()
        self.W = W
        P1 = W.P + 1
        self.g = nn.Sequential(nn.Linear(W.O + 1 + 3 * P1, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                               nn.Linear(width, 1))
        self.rho = nn.Parameter(torch.tensor(0.0))

    def node_logits(self, val, tag, op):
        W = self.W
        R = val.shape[0]
        nodes = (W.n_in + torch.arange(W.N, device=val.device))[None].expand(R, -1)
        nv = lookup(W, val, tag, nodes)
        av = lookup(W, val, tag, W.refs.flatten()[None].expand(R, -1)).view(R, W.N, 2)
        P1 = W.P + 1
        x = torch.cat([F.one_hot(op, W.O + 1), F.one_hot(av[..., 0], P1), F.one_hot(av[..., 1], P1),
                       F.one_hot(nv, P1)], -1).float()
        return self.g(x).squeeze(-1), nv < W.P, op < W.O       # (R, N), written, active

    def log_v(self, val, tag, op):
        lg, written, active = self.node_logits(val, tag, op)
        lw = F.logsigmoid(lg) * (written & active).float()
        lu = F.logsigmoid(self.rho) * (~written & active).float()
        return (lw + lu).sum(1)

    def forward(self, val, tag, op, t=None, truth=None):
        return self.log_v(val, tag, op).exp()


def make_v(kind, W, learned):
    if kind == "glob":
        return lambda val, tag, op, t, truth: v_glob(W, val, tag, op, truth)
    if kind == "loc":
        return lambda val, tag, op, t, truth: v_loc(W, val, tag, op, truth)
    return learned


# ----------------------------------------------------------------------------------------------------- shapley
def subset_table(n, device):
    bits = torch.tensor(list(itertools.product([0, 1], repeat=n)), dtype=torch.bool, device=device).flip(1)
    size = bits.sum(1)
    nn_ = n + 1                                                    # players: the n others and the cell itself
    w = torch.tensor([math.factorial(s) * math.factorial(nn_ - s - 1) / math.factorial(nn_) for s in range(n + 1)],
                     device=device)
    return bits, w[size]


def candidate_scores(W, V, val, tag, op, truth, t_next, cell, tagw, values, mode, players="all", mask="empty",
                     gen=None, budget=262144):
    """Score of writing each candidate value into `cell` (R,) with tag tagw (R,): values (R, C) candidate values.
    mode vmax: V of the next state; phi: Shapley value of the written cell for V in the next state (players: all
    cells, or the written cell and its argument cells). Returns (R, C)."""
    R, K = val.shape
    C = values.shape[1]
    ar = torch.arange(R, device=val.device)
    if mode == "vmax":
        v2 = val[:, None].repeat(1, C, 1)
        t2 = tag[:, None].repeat(1, C, 1)
        v2[ar[:, None], torch.arange(C, device=val.device)[None], cell[:, None]] = values
        t2[ar[:, None], torch.arange(C, device=val.device)[None], cell[:, None]] = tagw[:, None]
        rep = lambda x: x.repeat_interleave(C, 0)   # noqa: E731
        out = V(v2.view(R * C, K), t2.view(R * C, K), rep(op), rep(t_next), rep(truth))
        return out.view(R, C)
    # Shapley of the written cell: others = all other cells (or the argument cells), subsets of them kept
    if players == "all":
        others = torch.stack([torch.cat([torch.arange(K, device=val.device)[:c], torch.arange(K, device=val.device)[c + 1:]])
                              for c in range(K)])[cell]                       # (R, K-1)
    else:
        k = tagw - W.n_in
        refs = W.refs[k]                                                       # (R, 2) tags of the arguments
        m = tag[:, :, None] == refs[:, None, :]
        others = torch.where(m.any(1), m.float().argmax(1), cell[:, None].expand(-1, 2))   # missing -> dummy
    n = others.shape[1]
    bits, w = subset_table(n, val.device)                                      # (M, n), (M,)
    M = bits.shape[0]
    if mask == "random":
        rnd = torch.randint(0, W.P, (R, K), generator=gen, device=val.device)
    out = torch.zeros(R, C, device=val.device)
    per = max(1, budget // (M * (C + 1)))
    for i in range(0, R, per):
        sl = slice(i, i + per)
        r = val[sl].shape[0]
        ari = torch.arange(r, device=val.device)
        keep = torch.ones(r, M, K, dtype=torch.bool, device=val.device)
        keep.scatter_(2, others[sl][:, None, :].expand(r, M, n), bits[None].expand(r, M, n))
        keep[ari, :, cell[sl]] = True      # the written cell is handled by the variants; a missing argument's dummy
        # player points at the written cell, so masking it changes nothing (a null player)
        base_v = val[sl][:, None].expand(r, M, K)
        base_t = tag[sl][:, None].expand(r, M, K)
        if mask == "empty":
            mv = torch.where(keep, base_v, torch.full_like(base_v, W.EMPTY))
            mt = torch.where(keep, base_t, torch.full_like(base_t, W.none))
        else:
            mv = torch.where(keep, base_v, rnd[sl][:, None].expand(r, M, K))
            mt = base_t
        # variants: the written cell holds each candidate, or is absent
        vv = mv[:, :, None].repeat(1, 1, C + 1, 1)
        tt = mt[:, :, None].repeat(1, 1, C + 1, 1)
        cidx = cell[sl][:, None, None, None].expand(r, M, C + 1, 1)
        cand = torch.cat([values[sl], torch.full((r, 1), W.EMPTY, dtype=torch.long, device=val.device)], 1)
        if mask == "random":
            cand[:, -1] = rnd[sl].gather(1, cell[sl][:, None]).squeeze(1)
        vv.scatter_(3, cidx, cand[:, None, :, None].expand(r, M, C + 1, 1))
        ctag = tagw[sl][:, None].expand(r, C + 1).clone()
        if mask == "empty":
            ctag[:, -1] = W.none
        tt.scatter_(3, cidx, ctag[:, None, :, None].expand(r, M, C + 1, 1))
        rep = lambda x: x.repeat_interleave(M * (C + 1), 0)   # noqa: E731
        vals = V(vv.reshape(-1, K), tt.reshape(-1, K), rep(op[sl]), rep(t_next[sl]), rep(truth[sl])).view(r, M, C + 1)
        diff = vals[:, :, :C] - vals[:, :, C:]
        out[sl] = (w[None, :, None] * diff).sum(1)
    return out


def shapley_all_cells(W, V, val, tag, op, truth, t, mask="empty", gen=None, budget=262144):
    """Exact Shapley value of every cell for V(state) (R, K) (players: all cells)."""
    R, K = val.shape
    full_bits = torch.tensor(list(itertools.product([0, 1], repeat=K)), dtype=torch.bool, device=val.device)
    M = full_bits.shape[0]
    size = full_bits.sum(1)
    if mask == "random":
        rnd = torch.randint(0, W.P, (R, K), generator=gen, device=val.device)
    vals = torch.zeros(R, M, device=val.device)
    per = max(1, budget // M)
    for i in range(0, R, per):
        sl = slice(i, i + per)
        r = val[sl].shape[0]
        keep = full_bits[None].expand(r, M, K)
        bv, bt = val[sl][:, None].expand(r, M, K), tag[sl][:, None].expand(r, M, K)
        if mask == "empty":
            mv = torch.where(keep, bv, torch.full_like(bv, W.EMPTY))
            mt = torch.where(keep, bt, torch.full_like(bt, W.none))
        else:
            mv = torch.where(keep, bv, rnd[sl][:, None].expand(r, M, K))
            mt = bt
        rep = lambda x: x.repeat_interleave(M, 0)   # noqa: E731
        vals[sl] = V(mv.reshape(-1, K), mt.reshape(-1, K), rep(op[sl]), rep(t[sl]), rep(truth[sl])).view(r, M)
    index = {tuple(b.tolist()): j for j, b in enumerate(full_bits)}
    phi = torch.zeros(R, K, device=val.device)
    for c in range(K):
        for j, b in enumerate(full_bits):
            if b[c]:
                continue
            with_c = b.clone()
            with_c[c] = True
            s = int(size[j])
            wgt = math.factorial(s) * math.factorial(K - s - 1) / math.factorial(K)
            phi[:, c] += wgt * (vals[:, index[tuple(with_c.tolist())]] - vals[:, j])
    return phi


# ---------------------------------------------------------------------------------------------------- learners
class MoE(nn.Module):
    """Top-1 (Switch-style) MoE: a router and E small MLP experts on the node input; all experts' outputs are
    available (the router's targets compare them), only the routed one writes and learns."""

    def __init__(self, din, E, P, width=128):
        super().__init__()
        self.E, self.P = E, P
        self.router = nn.Sequential(nn.Linear(din, width), nn.GELU(), nn.Linear(width, E))
        self.w1 = nn.Parameter(torch.randn(E, din, width) / math.sqrt(din))
        self.b1 = nn.Parameter(torch.zeros(E, width))
        self.w2 = nn.Parameter(torch.randn(E, width, width) / math.sqrt(width))
        self.b2 = nn.Parameter(torch.zeros(E, width))
        self.w3 = nn.Parameter(torch.randn(E, width, P) / math.sqrt(width))
        self.b3 = nn.Parameter(torch.zeros(E, P))

    def experts(self, x):
        h = F.gelu(torch.einsum("rd,edw->rew", x, self.w1) + self.b1)
        h = F.gelu(torch.einsum("rew,ewv->rev", h, self.w2) + self.b2)
        return torch.einsum("rew,ewp->rep", h, self.w3) + self.b3          # (R, E, P)


class Writer(nn.Module):
    def __init__(self, W, width=256):
        super().__init__()
        self.W = W
        self.net = nn.Sequential(nn.Linear(feature_dim(W), width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, W.K))

    def forward(self, val, tag, op, t):
        return self.net(features(self.W, val, tag, op, t))


def target(scores, args):
    """Soft target over candidates: softmax(score / tau); with --tau_mode range the scores of a row are first divided
    by their spread (at least --tau_floor), so phi and vmax give equally sharp targets."""
    if args.tau_mode == "range":
        spread = (scores.max(-1, keepdim=True).values - scores.min(-1, keepdim=True).values).clamp(min=args.tau_floor)
        scores = scores / spread
    return (scores / args.tau).softmax(-1)


def sample(logits, eps, gen, greedy):
    if greedy:
        return logits.argmax(-1)
    p = (1 - eps) * logits.softmax(-1) + eps / logits.shape[-1]
    return torch.multinomial(p, 1, generator=gen).squeeze(-1)


class Fixed:
    """Fixed experts for --exp router / write: O right tables at shuffled places, the rest broken random tables."""

    def __init__(self, W, E, seed):
        g = torch.Generator().manual_seed(seed + 7)
        self.place = torch.randperm(E, generator=g)[:W.O].to(W.device)       # expert of op o
        tables = torch.randint(0, W.P, (E, W.P, W.P), generator=g).to(W.device)
        tables[self.place] = W.table
        self.tables, self.W = tables, W

    def logits(self, o, a):
        W = self.W
        v = self.tables[:, a[:, 0].clamp(max=W.P - 1), a[:, 1].clamp(max=W.P - 1)].T          # (R, E)
        return F.one_hot(v, W.P).float() * 20.0


def rollout(W, tasks, cfg, moe, writer, fixed, gen, greedy=False, oracle_route=False, oracle_expert=False,
            write_mode="oracle", record=True):
    """Hard episode. Returns the records per step and success."""
    val, tag, op = tasks["val"].clone(), tasks["tag"].clone(), tasks["op"]
    R = val.shape[0]
    recs = []
    for k in range(tasks["n_act"]):
        kk = torch.full((R,), k, dtype=torch.long, device=val.device)
        x, o, a = step_input(W, val, tag, op, kk)
        if oracle_expert and fixed is None:
            all_lg = F.one_hot(local_value(W, o, a).clamp(max=W.P - 1), W.P).float()[:, None, :] * 20.0
            all_lg = all_lg.expand(R, max(1, moe.E if moe is not None else 1), W.P)
        elif fixed is not None:
            all_lg = fixed.logits(o, a)
        else:
            all_lg = moe.experts(x)
        E = all_lg.shape[1]
        if oracle_route:
            e = fixed.place[o.clamp(max=W.O - 1)] if fixed is not None else o.clamp(max=E - 1)
            r_lg = None
        else:
            r_lg = moe.router(x)
            e = sample(r_lg, cfg.eps_r, gen, greedy)
        lg = all_lg[torch.arange(R, device=val.device), e]
        v = sample(lg, 0.0 if (oracle_expert or fixed is not None) else cfg.eps_v, gen, greedy or fixed is not None)
        if write_mode == "oracle":
            c = oracle_write(W, val, tag, k)
            w_lg = None
        elif write_mode == "random":
            c = torch.randint(0, W.K, (R,), generator=gen, device=val.device)
            w_lg = None
        else:
            w_lg = writer(val, tag, op, kk)
            c = sample(w_lg, cfg.eps_wr, gen, greedy)
        if record:
            recs.append({"val": val.clone(), "tag": tag.clone(), "k": kk, "x": x, "o": o, "a": a, "e": e, "v": v,
                         "c": c, "all_lg": all_lg, "r_lg": r_lg, "w_lg": w_lg,
                         "local_ok": v == local_value(W, o, a), "glob_ok": v == tasks["truth"][:, k]})
        val = val.clone()
        tag = tag.clone()
        ar = torch.arange(R, device=val.device)
        val[ar, c] = v
        tag[ar, c] = W.n_in + k
    last = W.n_in + tasks["n_act"] - 1
    fin = lookup(W, val, tag, torch.full((R, 1), last, device=val.device)).squeeze(1)
    success = fin == tasks["truth"][:, tasks["n_act"] - 1]
    return recs, success, val, tag


# -------------------------------------------------------------------------------------------------- experiments
def auc(pos, neg):
    """P(score of a positive > score of a negative), ties half."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    pos, neg = pos.float().flatten(), neg.float().flatten()
    if len(pos) * len(neg) > 4e6:
        g = torch.Generator(device=pos.device).manual_seed(0)
        pos = pos[torch.randint(0, len(pos), (2000,), generator=g, device=pos.device)]
        neg = neg[torch.randint(0, len(neg), (2000,), generator=g, device=neg.device)]
    d = pos[:, None] - neg[None, :]
    return round(((d > 0).float().mean() + 0.5 * (d == 0).float().mean()).item(), 4)


def noisy_rollout(W, tasks, eps, eps_w, gen):
    """The noisy oracle system of --exp diag: right value unless a slip (chance eps), oracle write unless a random
    write (chance eps_w)."""
    val, tag, op = tasks["val"].clone(), tasks["tag"].clone(), tasks["op"]
    R = val.shape[0]
    ar = torch.arange(R, device=val.device)
    states, steps = [], []
    for k in range(tasks["n_act"]):
        kk = torch.full((R,), k, dtype=torch.long, device=val.device)
        _, o, a = step_input(W, val, tag, op, kk)
        right = local_value(W, o, a)
        right = torch.where(right < W.P, right, torch.randint(0, W.P, (R,), generator=gen, device=val.device))
        slip = torch.rand(R, generator=gen, device=val.device) < eps
        wrong = (right + torch.randint(1, W.P, (R,), generator=gen, device=val.device)) % W.P
        v = torch.where(slip, wrong, right)
        c = oracle_write(W, val, tag, k)
        rw = torch.rand(R, generator=gen, device=val.device) < eps_w
        c = torch.where(rw, torch.randint(0, W.K, (R,), generator=gen, device=val.device), c)
        states.append((val.clone(), tag.clone(), kk.clone()))
        steps.append({"v": v, "c": c, "local_ok": v == local_value(W, o, a), "glob_ok": v == tasks["truth"][:, k]})
        val, tag = val.clone(), tag.clone()
        val[ar, c] = v
        tag[ar, c] = W.n_in + k
    states.append((val.clone(), tag.clone(), torch.full((R,), tasks["n_act"], dtype=torch.long, device=val.device)))
    last = W.n_in + tasks["n_act"] - 1
    fin = lookup(W, val, tag, torch.full((R, 1), last, device=val.device)).squeeze(1)
    success = fin == tasks["truth"][:, tasks["n_act"] - 1]
    node_ok = lookup(W, val, tag, (W.n_in + torch.arange(W.N, device=val.device))[None].expand(R, -1)) == tasks["truth"]
    return states, steps, success, node_ok


def exp_diag(args, W, log, dev, gen):
    """H1 H2 H3 H9."""
    N = W.N
    vend, vbn, vnode = VEnd(W).to(dev), VBN(W).to(dev), VEnd(W, outputs=N).to(dev)
    opt = torch.optim.Adam(list(vend.parameters()) + list(vbn.parameters()) + list(vnode.parameters()), lr=args.lr)
    curve = []
    for step in range(1, args.updates + 1):
        tasks = W.tasks(args.batch, gen, N)
        states, steps, success, node_ok = noisy_rollout(W, tasks, args.eps, args.eps_w, gen)
        val = torch.cat([s[0] for s in states])
        tag = torch.cat([s[1] for s in states])
        t = torch.cat([s[2] for s in states])
        T1 = len(states)
        op, y = tasks["op"].repeat(T1, 1), success.float().repeat(T1)
        ny = node_ok.float().repeat(T1, 1)
        l1 = F.binary_cross_entropy_with_logits(vend.logits(val, tag, op, t).squeeze(-1), y)
        p_bn = vbn.log_v(val, tag, op).exp().clamp(1e-6, 1 - 1e-6)
        l2 = F.binary_cross_entropy(p_bn, y)
        l3 = F.binary_cross_entropy_with_logits(vnode.logits(val, tag, op, t), ny)
        opt.zero_grad()
        (l1 + l2 + l3).backward()
        opt.step()
        if step % args.log_every == 0 or step == args.updates:
            curve.append({"step": step, "loss_end": round(l1.item(), 4), "loss_bn": round(l2.item(), 4),
                          "loss_node": round(l3.item(), 4)})
            log(f"diag step {step}: losses V end {l1.item():.4f}, V bn {l2.item():.4f}, V node {l3.item():.4f}, "
                f"success rate {success.float().mean().item():.3f}")
    vend.eval(), vbn.eval(), vnode.eval()
    res = {"curve": curve}
    with torch.no_grad():
        tg = torch.Generator(device=dev).manual_seed(99)
        tasks = W.tasks(args.test, tg, N)
        states, steps, success, node_ok = noisy_rollout(W, tasks, args.eps, args.eps_w, tg)
        op, truth = tasks["op"], tasks["truth"]
        res["success_rate"] = round(success.float().mean().item(), 4)
        # H1: V predicts success from every state; the verifier agrees with local correctness
        h1 = {}
        for i, (val, tag, t) in enumerate(states):
            pe = vend(val, tag, op, t)
            pb = vbn(val, tag, op)
            h1[f"after_{i}_steps"] = {"auc_end": auc(pe[success], pe[~success]), "auc_bn": auc(pb[success], pb[~success]),
                                      "brier_end": round(((pe - success.float()) ** 2).mean().item(), 4)}
        val, tag, t = states[-1]
        lg, written, active = vbn.node_logits(val, tag, op)
        loc_now = torch.stack([lookup(W, val, tag, torch.full((len(val), 1), W.n_in + k, device=dev)).squeeze(1)
                               == local_value(W, op[:, k], lookup(W, val, tag, W.refs[k][None].expand(len(val), -1)))
                               for k in range(N)], 1)
        m = written & active
        h1["verifier_auc_vs_local_ok"] = auc(lg[m & loc_now], lg[m & ~loc_now])
        res["H1"] = h1
        log(f"H1: {json.dumps(h1)}")
        # H2: Shapley over cells at the final state localises the wrong cells
        Vs = {"end": vend, "bn": vbn, "glob": make_v("glob", W, None), "loc": make_v("loc", W, None)}
        h2, h3 = {}, {}
        sub = slice(0, min(args.test, 512))
        vS, tS, tt = val[sub], tag[sub], t[sub]
        opS, trS = op[sub], truth[sub]
        cell_node = tS - W.n_in                                                # node index held by each cell
        is_node = (cell_node >= 0) & (cell_node < N)
        cn = cell_node.clamp(0, N - 1)
        glob_right = vS == trS.gather(1, cn)
        av_c = lookup(W, vS, tS, W.refs[cn].flatten(1)).view(len(vS), W.K, 2)
        loc_right = vS == torch.stack([local_value(W, opS.gather(1, cn[:, j:j + 1]).squeeze(1), av_c[:, j])
                                       for j in range(W.K)], 1)
        for vk, V in Vs.items():
            for mk in ("empty", "random"):
                phi = shapley_all_cells(W, V, vS, tS, opS, trS, tt, mk, tg)
                key = f"V_{vk}_mask_{mk}"
                h2[key] = {"auc_globally_right_vs_wrong": auc(phi[is_node & glob_right], phi[is_node & ~glob_right]),
                           "auc_locally_right_vs_wrong": auc(phi[is_node & loc_right], phi[is_node & ~loc_right]),
                           "mean_phi_right_node": round(phi[is_node & glob_right].mean().item(), 4) if (is_node & glob_right).any() else None,
                           "mean_phi_wrong_node": round(phi[is_node & ~glob_right].mean().item(), 4) if (is_node & ~glob_right).any() else None,
                           "mean_phi_input": round(phi[tS < W.n_in].mean().item(), 4),
                           "mean_phi_empty": round(phi[tS == W.none].mean().item(), 4) if (tS == W.none).any() else None}
        res["H2"] = h2
        log("H2: " + json.dumps(h2))
        # H3: credit of locally right steps in failed episodes, per credit kind
        fail = ~success[sub]
        for vk, V in Vs.items():
            for mk in ("empty", "random"):
                pos_phi, pos_dv, cnt = 0, 0, 0
                for k in range(N):
                    v0, t0, k0 = states[k][0][sub], states[k][1][sub], states[k][2][sub]
                    v1, t1_, k1 = states[k + 1][0][sub], states[k + 1][1][sub], states[k + 1][2][sub]
                    st = steps[k]
                    good = fail & st["local_ok"][sub]
                    if not good.any():
                        continue
                    c = st["c"][sub]
                    score = candidate_scores(W, V, v0, t0, opS, trS, k1, c, torch.full_like(c, W.n_in + k),
                                             st["v"][sub][:, None], "phi", "all", mk, tg)[:, 0]
                    dv = V(v1, t1_, opS, k1, trS) - V(v0, t0, opS, k0, trS)
                    pos_phi += int((score[good] > 1e-6).sum())
                    pos_dv += int((dv[good] > 1e-6).sum())
                    cnt += int(good.sum())
                h3[f"V_{vk}_mask_{mk}"] = {"locally_right_steps_in_failed_episodes": cnt,
                                           "share_positive_phi": round(pos_phi / max(1, cnt), 4),
                                           "share_positive_dV": round(pos_dv / max(1, cnt), 4)}
        h3["terminal"] = {"share_positive": 0.0, "note": "failed episodes get R - mean < 0 for every step"}
        res["H3"] = h3
        log("H3: " + json.dumps(h3))
        # H9: influence of each cell on each node's final correctness (Shapley of V node_j) vs the program DAG
        anc = torch.zeros(N, W.n_in + N, dtype=torch.bool, device=dev)
        for k in range(N):
            for r in W.refs[k].tolist():
                anc[k, r] = True
                if r >= W.n_in:
                    anc[k] |= anc[r - W.n_in]
            anc[k, W.n_in + k] = True                                          # a node depends on itself
        pos, neg = [], []
        for j in range(N):
            Vj = lambda val, tag, op, t, truth, j=j: torch.sigmoid(vnode.logits(val, tag, op, t)[:, j])  # noqa: E731
            phi = shapley_all_cells(W, Vj, vS, tS, opS, trS, tt, "random", tg).abs()
            held = tS.clamp(max=W.n_in + N - 1)
            real = tS < W.n_in + N
            is_anc = anc[j][held]
            pos.append(phi[real & is_anc])
            neg.append(phi[real & ~is_anc])
        res["H9"] = {"auc_ancestor_vs_not": auc(torch.cat(pos), torch.cat(neg))}
        log("H9: " + json.dumps(res["H9"]))
    return res


def evaluate(W, args, moe, writer, fixed, dev, n_act, exp, md):
    tg = torch.Generator(device=dev).manual_seed(4321)
    tasks = W.tasks(args.test, tg, n_act)
    recs, success, val, tag = rollout(W, tasks, args, moe, writer, fixed, tg, greedy=True, **md)
    out = {"n_act": n_act, "success": round(success.float().mean().item(), 4),
           "step_local_acc": round(torch.stack([r["local_ok"] for r in recs]).float().mean().item(), 4),
           "step_glob_acc": round(torch.stack([r["glob_ok"] for r in recs]).float().mean().item(), 4)}
    if fixed is not None and exp == "router":
        out["routing_acc"] = round(torch.stack([(r["e"] == fixed.place[r["o"].clamp(max=W.O - 1)]) for r in recs])
                                   .float().mean().item(), 4)
    if exp in ("moe", "full", "experts"):
        o = torch.cat([r["o"] for r in recs])
        e = torch.cat([r["e"] for r in recs])
        joint = torch.zeros(W.O, max(int(e.max()) + 1, 1), device=dev)
        joint.index_put_((o.clamp(max=W.O - 1), e), torch.ones_like(o, dtype=torch.float), accumulate=True)
        p = joint / joint.sum()
        po, pe = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
        mi = (p * (p / (po * pe + 1e-12) + 1e-12).log()).sum().item()
        out["mi_op_expert_bits"] = round(mi / math.log(2), 4)
        out["experts_used"] = int((joint.sum(0) > 0).sum())
    if exp in ("write", "full"):
        needed_over = 0
        for k, r in enumerate(recs):
            need = torch.tensor(sorted(W.needed_after[k]) or [-1], device=dev)
            prev_tag = r["tag"].gather(1, r["c"][:, None]).squeeze(1)
            prev_val = r["val"].gather(1, r["c"][:, None]).squeeze(1)
            needed_over += int(((prev_tag[:, None] == need[None]).any(1) & (prev_val != W.EMPTY)).sum())
        out["overwrite_needed_per_episode"] = round(needed_over / args.test, 4)
    return out


def modes(exp):
    return {"router": dict(oracle_route=False, oracle_expert=False, write_mode="oracle"),
            "experts": dict(oracle_route=True, oracle_expert=False, write_mode="oracle"),
            "write": dict(oracle_route=True, oracle_expert=False, write_mode="learn"),
            "full": dict(oracle_route=False, oracle_expert=False, write_mode="learn"),
            "moe": dict(oracle_route=False, oracle_expert=False, write_mode="oracle")}[exp]


def exp_learn(args, W, log, dev, gen):
    """H4 H5 H6 H7 H8 H10: router / experts / write / full / moe."""
    exp = args.exp
    md = modes(exp)
    E = args.experts if exp in ("moe", "full") else (2 * W.O if exp == "router" else W.O)
    din = W.O + 1 + 2 * (W.P + 1)
    moe = MoE(din, E, W.P).to(dev)
    fixed = Fixed(W, E, args.seed) if exp in ("router", "write") else None
    writer = Writer(W).to(dev) if md["write_mode"] == "learn" else None
    if args.arm == "random" and writer is not None:
        md["write_mode"] = "random"
    if args.arm == "oracle":
        md = dict(md, write_mode="oracle") if exp == "write" else md
    vlearn = None
    if args.V == "end":
        vlearn = VEnd(W).to(dev)
    elif args.V == "bn":
        vlearn = VBN(W).to(dev)
    V = make_v(args.V, W, vlearn)
    params = list(moe.parameters()) + (list(writer.parameters()) if writer is not None else [])
    opt = torch.optim.Adam(params, lr=args.lr)
    vopt = torch.optim.Adam(vlearn.parameters(), lr=args.lr) if vlearn is not None else None
    chain_curr = W.program == "chain" and args.curriculum
    n_act = 1 if chain_curr else W.N
    curve, t0 = [], time.time()
    learn_router = exp in ("router", "full", "moe")
    learn_experts = exp in ("experts", "full", "moe")
    learn_writer = writer is not None and md["write_mode"] == "learn"
    for step in range(1, args.updates + 1):
        G = args.group if args.arm == "rl" else 1
        tasks = W.tasks(args.batch // G, gen, n_act)
        if G > 1:
            tasks = {k: (v.repeat_interleave(G, 0) if torch.is_tensor(v) else v) for k, v in tasks.items()}
        stats = {}
        if args.arm == "backprop" and exp == "experts":
            loss = backprop_loss(W, tasks, moe)
            stats["loss"] = loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                recs, success, fval, ftag = rollout(W, tasks, args, moe, writer, fixed, gen, **md)
            R = len(success)
            stats["train_success"] = success.float().mean().item()
            # V learns from the outcomes (labels: success); all states of the episode
            if vlearn is not None:
                vals = torch.cat([r["val"] for r in recs] + [fval])
                tags = torch.cat([r["tag"] for r in recs] + [ftag])
                ts = torch.cat([r["k"] for r in recs] + [torch.full((R,), n_act, dtype=torch.long, device=dev)])
                ops = tasks["op"].repeat(len(recs) + 1, 1)
                ys = success.float().repeat(len(recs) + 1)
                if args.V == "end":
                    vl = F.binary_cross_entropy_with_logits(vlearn.logits(vals, tags, ops, ts).squeeze(-1), ys)
                else:
                    vl = F.binary_cross_entropy(vlearn.log_v(vals, tags, ops).exp().clamp(1e-6, 1 - 1e-6), ys)
                vopt.zero_grad()
                vl.backward()
                vopt.step()
                stats["v_loss"] = vl.item()
            losses = []
            if args.arm == "rl":
                base = success.float().view(-1, G).mean(1).repeat_interleave(G)
                adv = (success.float() - base)
                for r in recs:
                    x = r["x"]
                    if learn_experts:
                        lg = moe.experts(x)[torch.arange(R, device=dev), r["e"]]
                        losses.append(-(adv * lg.log_softmax(-1).gather(1, r["v"][:, None]).squeeze(1)).mean())
                    if learn_router:
                        losses.append(-(adv * moe.router(x).log_softmax(-1).gather(1, r["e"][:, None]).squeeze(1)).mean())
                    if learn_writer:
                        wl = writer(r["val"], r["tag"], tasks["op"], r["k"])
                        losses.append(-(adv * wl.log_softmax(-1).gather(1, r["c"][:, None]).squeeze(1)).mean())
            elif args.arm == "supervised" and learn_experts:
                for r in recs:
                    want = local_value(W, r["o"], r["a"])
                    ok = want < W.P
                    lg = moe.experts(r["x"])[torch.arange(R, device=dev), r["e"]]
                    if ok.any():
                        losses.append(F.cross_entropy(lg[ok], want[ok]))
            elif args.arm in ("score", "oracle", "random"):
                for r in recs:
                    tagw = W.n_in + r["k"]
                    kn = r["k"] + 1
                    allv = torch.arange(W.P, device=dev)[None].expand(R, -1)
                    if learn_experts or learn_router:
                        with torch.no_grad():
                            sc = candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"], kn, r["c"],
                                                  tagw, allv, args.score, args.players, args.mask, gen)
                        if learn_experts:
                            lg = moe.experts(r["x"])[torch.arange(R, device=dev), r["e"]]
                            q = target(sc, args)
                            losses.append(-(q * lg.log_softmax(-1)).sum(-1).mean())
                        if learn_router:
                            ev = r["all_lg"].argmax(-1)                          # each expert's answer (R, E)
                            se = sc.gather(1, ev)
                            qr = target(se, args)
                            rl_ = moe.router(r["x"])
                            losses.append(-(qr * rl_.log_softmax(-1)).sum(-1).mean())
                            probs = rl_.softmax(-1)
                            frac = F.one_hot(r["e"], E).float().mean(0)
                            losses.append(args.balance * E * (frac * probs.mean(0)).sum())
                            stats["router_target_max"] = qr.max(-1).values.mean().item()
                    if learn_writer and args.arm == "score":
                        with torch.no_grad():
                            K = W.K
                            cells = torch.arange(K, device=dev)[None].expand(R, -1)
                            if args.write_score == "vmax":
                                ws = torch.stack([candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"],
                                                                   kn, cells[:, j], tagw, r["v"][:, None], "vmax")[:, 0]
                                                  for j in range(K)], 1)
                            else:
                                ws = torch.stack([candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"],
                                                                   kn, cells[:, j], tagw, r["v"][:, None], "phi",
                                                                   args.players, args.mask, gen)[:, 0]
                                                  for j in range(K)], 1)
                        wl = writer(r["val"], r["tag"], tasks["op"], r["k"])
                        qw = target(ws, args)
                        losses.append(-(qw * wl.log_softmax(-1)).sum(-1).mean())
            if losses:
                loss = sum(losses) / len(losses)
                if torch.isfinite(loss):
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                stats["loss"] = loss.item()
        if step % args.log_every == 0 or step == args.updates:
            sec = (time.time() - t0) / step
            log(f"{exp} step {step}/{args.updates} ({sec:.3f}s/step, ~{sec * (args.updates - step) / 60:.0f} min left): "
                f"nodes {n_act}, " + ", ".join(f"{k} {v:.4f}" for k, v in stats.items()))
        if step % args.eval_every == 0 or step == args.updates:
            with torch.no_grad():
                ev = evaluate(W, args, moe, writer, fixed, dev, n_act, exp, md)
                full = evaluate(W, args, moe, writer, fixed, dev, W.N, exp, md) if n_act < W.N else ev
            curve.append({"step": step, "test": ev, "test_all_nodes": full})
            log(f"{exp} step {step} TEST nodes {n_act}: {ev}; all {W.N} nodes: {full}")
            if chain_curr and ev["success"] >= args.curr_success and n_act < W.N:
                n_act += 1
                log(f"curriculum: chains of {n_act} nodes")
    with torch.no_grad():
        final = evaluate(W, args, moe, writer, fixed, dev, W.N, exp, md)
    log(f"FINAL TEST all {W.N} nodes: {final}")
    return {"curve": curve, "final": final, "reached_nodes": n_act}


def backprop_loss(W, tasks, moe):
    """Experts only (oracle router and writer): soft cells, the final node's cross-entropy, backprop through all
    steps (the differentiable path the author's rule does not need)."""
    val, tag, op = tasks["val"].clone(), tasks["tag"].clone(), tasks["op"]
    R = val.shape[0]
    P1 = W.P + 1
    soft = F.one_hot(val, P1).float()
    ar = torch.arange(R, device=val.device)
    for k in range(tasks["n_act"]):
        refs = W.refs[k][None].expand(R, -1)
        m = tag[:, :, None] == refs[:, None, :]
        idx = m.float().argmax(1)
        arg = soft[ar[:, None], idx]                                            # (R, 2, P1)
        arg = torch.where(m.any(1)[..., None], arg, F.one_hot(torch.full_like(idx, W.P), P1).float())
        o = op[:, k]
        x = torch.cat([F.one_hot(o, W.O + 1).float(), arg[:, 0], arg[:, 1]], -1)
        e = o.clamp(max=moe.E - 1)
        p = moe.experts(x)[ar, e].softmax(-1)
        c = oracle_write(W, val, tag, k)
        soft = soft.clone()
        soft[ar, c] = torch.cat([p, torch.zeros(R, 1, device=val.device)], -1)
        val = val.clone()
        tag = tag.clone()
        val[ar, c] = 0                                                          # hard copy only tracks occupancy
        tag[ar, c] = W.n_in + k
    last = W.n_in + tasks["n_act"] - 1
    m = tag == last
    fin = soft[ar, m.float().argmax(1)]
    return F.nll_loss((fin[:, :W.P] + 1e-9).log(), tasks["truth"][:, tasks["n_act"] - 1])


# ------------------------------------------------------------------------------------------------------ summary
def summary(folder: Path):
    rows = []
    for p in sorted(folder.glob("*.json")):
        r = json.loads(p.read_text())
        rows.append((p.stem, r["config"], r["result"]))
    lines = []
    for exp in ("diag", "router", "experts", "write", "full", "moe"):
        sel = [x for x in rows if x[1]["exp"] == exp]
        if not sel:
            continue
        lines.append(f"== {exp}")
        groups = {}
        for name, c, res in sel:
            key = name.rsplit("_s", 1)[0]
            groups.setdefault(key, []).append(res)
        for key in sorted(groups):
            rs = groups[key]
            if exp == "diag":
                h2 = rs[0]["H2"]
                best = max(h2.items(), key=lambda kv: kv[1]["auc_globally_right_vs_wrong"] or 0)
                lines.append(f"  {key} ({len(rs)} seeds): success {[r['success_rate'] for r in rs]}; "
                             f"H1 auc end after 1 step {[r['H1']['after_1_steps']['auc_end'] for r in rs]}, verifier "
                             f"{[r['H1']['verifier_auc_vs_local_ok'] for r in rs]}; H2 best {best[0]} "
                             f"{best[1]['auc_globally_right_vs_wrong']}; H9 {[r['H9']['auc_ancestor_vs_not'] for r in rs]}")
            else:
                fin = [r["final"]["success"] for r in rs]
                m = sum(fin) / len(fin)
                lines.append(f"  {key:40s} success {m:.3f} {fin} reached nodes {[r['reached_nodes'] for r in rs]}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary.txt").write_text(text + "\n")


# -------------------------------------------------------------------------------------------------------- check
def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    for prog, N in (("chain", 3), ("tree", 3)):
        W = World(7, 3, prog, N, 1 if prog == "tree" else 2, dev)
        tasks = W.tasks(64, gen, N)
        args = parse([])
        _, ok, _, _ = rollout(W, tasks, args, None, None, None, gen, greedy=True, oracle_route=True, oracle_expert=True,
                              write_mode="oracle")
        assert ok.all(), f"oracle system must solve {prog}"
        states, steps, success, node_ok = noisy_rollout(W, tasks, 0.0, 0.0, gen)
        assert success.all()
        for val, tag, t in states:
            assert (v_glob(W, val, tag, tasks["op"], tasks["truth"]) == 1).all()
            assert (v_loc(W, val, tag, tasks["op"]) == 1).all()
        # Shapley of every cell against brute force on a random V
        Wt = World(7, 3, prog, N, 1, dev)
        lin = torch.randn(feature_dim(Wt))
        Vr = lambda val, tag, op, t, truth: torch.tanh(features(Wt, val, tag, op, t) @ lin)   # noqa: E731
        tk = Wt.tasks(3, gen, N)
        val, tag = tk["val"].clone(), tk["tag"].clone()
        val[:, -1], tag[:, -1] = 3, Wt.n_in                                       # a written node
        t = torch.full((3,), 1, dtype=torch.long)
        phi = shapley_all_cells(Wt, Vr, val, tag, tk["op"], tk["truth"], t, "empty")
        K = Wt.K
        for r in range(3):
            def vS(S):
                vv, tt = val[r:r + 1].clone(), tag[r:r + 1].clone()
                for c in range(K):
                    if c not in S:
                        vv[0, c], tt[0, c] = Wt.EMPTY, Wt.none
                return float(Vr(vv, tt, tk["op"][r:r + 1], t[r:r + 1], None))
            for c in range(K):
                s = 0.0
                others = [i for i in range(K) if i != c]
                for size in range(K):
                    for S in itertools.combinations(others, size):
                        wgt = math.factorial(size) * math.factorial(K - size - 1) / math.factorial(K)
                        s += wgt * (vS(set(S) | {c}) - vS(set(S)))
                assert abs(s - float(phi[r, c])) < 1e-4, (s, float(phi[r, c]))
            cs = candidate_scores(Wt, Vr, val[r:r + 1].clone(), tag[r:r + 1].clone(), tk["op"][r:r + 1],
                                  tk["truth"][r:r + 1], t[r:r + 1], torch.tensor([K - 1]), torch.tensor([Wt.n_in]),
                                  torch.tensor([[3]]), "phi", "all", "empty")
            assert abs(float(cs[0, 0]) - float(phi[r, K - 1])) < 1e-4, (float(cs[0, 0]), float(phi[r, K - 1]))
        print(f"check {prog}: oracle solves, oracle V = 1 on right runs, Shapley = brute force, candidate score = Shapley")
    log = Log(None)
    for exp, extra in (("diag", []), ("router", []), ("experts", []), ("experts", ["--arm", "rl"]),
                       ("experts", ["--arm", "backprop"]), ("experts", ["--arm", "supervised"]),
                       ("experts", ["--V", "bn", "--score", "phi"]), ("experts", ["--V", "end", "--score", "vmax"]),
                       ("write", []), ("write", ["--write_score", "phi", "--players", "scope"]), ("full", ["--V", "bn"]),
                       ("moe", ["--ops", "5", "--experts", "4"])):
        args = parse(["--exp", exp, "--updates", "3", "--batch", "16", "--test", "32", "--eval_every", "2",
                      "--log_every", "1", "--nodes", "3"] + extra)
        W = World(args.P, args.ops, args.program, args.nodes, args.scratch, dev)
        g = torch.Generator().manual_seed(1)
        res = exp_diag(args, W, log, dev, g) if exp == "diag" else exp_learn(args, W, log, dev, g)
        print(f"check: {exp} {' '.join(extra)} ran")
        del res
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", choices=["diag", "router", "experts", "write", "full", "moe"], default="diag")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/cells")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--P", type=int, default=7, help="values mod P")
    p.add_argument("--ops", type=int, default=3, help="operations (3: add, sub, mul; more: random tables)")
    p.add_argument("--program", choices=["chain", "tree"], default="chain")
    p.add_argument("--nodes", type=int, default=3)
    p.add_argument("--scratch", type=int, default=2, help="empty cells at the start")
    p.add_argument("--experts", type=int, default=6, help="experts of the MoE (moe, full)")
    p.add_argument("--arm", choices=["score", "rl", "backprop", "supervised", "random", "oracle"], default="score")
    p.add_argument("--V", choices=["end", "bn", "glob", "loc"], default="loc")
    p.add_argument("--score", choices=["phi", "vmax"], default="phi")
    p.add_argument("--write_score", choices=["vmax", "phi"], default="vmax", help="the writer's target (author: vmax)")
    p.add_argument("--players", choices=["all", "scope"], default="all")
    p.add_argument("--mask", choices=["empty", "random"], default="random")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--tau_mode", choices=["range", "abs"], default="range")
    p.add_argument("--tau_floor", type=float, default=0.05, help="range mode: smallest spread (noise stays flat)")
    p.add_argument("--balance", type=float, default=0.01, help="router load-balancing loss (Switch)")
    p.add_argument("--eps", type=float, default=0.2, help="diag: chance of a wrong value per step")
    p.add_argument("--eps_w", type=float, default=0.05, help="diag: chance of a random write")
    p.add_argument("--eps_v", type=float, default=0.1, help="exploration of the experts' values")
    p.add_argument("--eps_r", type=float, default=0.1, help="exploration of the router")
    p.add_argument("--eps_wr", type=float, default=0.1, help="exploration of the writer")
    p.add_argument("--curriculum", type=int, default=1, help="chains: start with 1 node, add one at --curr_success")
    p.add_argument("--curr_success", type=float, default=0.8)
    p.add_argument("--group", type=int, default=4, help="rl: plays per task")
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--test", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=50)
    return p.parse_args(argv)


def main():
    args = parse()
    torch.set_num_threads(1)
    if args.check:
        check()
        return
    if args.summary:
        summary(Path(args.summary))
        return
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    W = World(args.P, args.ops, args.program, args.nodes, args.scratch, dev)
    if not args.name:
        args.name = f"{args.exp}_s{args.seed}"
    out = Path(args.out)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, cells {W.K}, inputs {W.n_in}, nodes {W.N}, config {json.dumps(vars(args))}")
    t0 = time.time()
    res = exp_diag(args, W, log, dev, gen) if args.exp == "diag" else exp_learn(args, W, log, dev, gen)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": res}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
