"""Recursive Dreamer (2026-12-02, cells part 9): the author's architecture, now the main direction. Design, decisions,
hypotheses and the three test tiers: NOTES_rdreamer.md.

The system and the task stay (nocheat.py: registers without hints; transformer trunk, a router mixing its top-k experts
(--topk, default 2), a pointer writer; the answer is the value written at the last step). Only learning changes, and no
gradient ever goes from one step to another (an expert could be anything that learns from input -> target pairs).

Segment = steps a..b of the system's computation from a start state, with a goal at its end: the right answer (the
whole chain) or a state (the cells after step b). Accepting a segment costs its mismatch at the end, in nats:
  answer goal: -log p(right answer) of step b (the ordinary error, p >= 1e-3);
  state goal:  lam * (-log p(goal value) - log p(goal cell) of step b + H for every other cell differing from the goal);
and the step at the end (its experts, router weights, writer) learns towards the goal from its own input, alone.
Instead the Dreamer may cut the segment: change the state after step t (the value or the cell of step t's write):
  left part a..t: its goal is the changed state (the mismatch 'before');
  right part t+1..b: recomputed by the real system from the changed state, with the old goal (the gain 'after').
Each part is accepted or cut again (the author's 'accept or dig in'), down to single steps. Reward of a cut =
cost(accept) - cost(left) - cost(right) - cut_cost: the author's r = gain + penalty in one unit (changing the answer
itself gains exactly 0, so only a cheap change with a large effect pays). A recomputation runs only inside its segment,
from the change to the segment's end; a side change of another cell shows as a mismatch at the left goal (the author's
example A, B). A tree of cuts is a set of forced states at segment ends, so the order of the passes does not matter.

Real analysis of a batch (--arm dreamer): the system's run gives the root segments; per level the Dreamer proposes --M
cuts per segment (its actor, --eps uniform), each is recomputed for real, and the segment takes the best by real gain
plus the critic's estimate of what digging its parts could add, if above 0, else accepts; --depth levels. Then a cut
stays only if its parts cost less than accepting (--prune), and every leaf teaches the step at its end (--teach local).
The Dreamer is Hafner's: a world model learned on the real recomputations, actor and critic learned in imagination.
World model: RSSM, deterministic (the system is greedy): h_s sums up the task and the whole computation up to step s;
prior h_s+1 = f(h_s, attention over the task, step s's forced write); posterior h_s = g(prior, what step s saw and did:
the cells before it, its value and cell distributions, its decisions); heads decode a step. Imagination: real roots ->
posterior states; a cut = the prior rolled from the changed step to the segment's end; costs decoded from the states.
Actor and critic: a small transformer over the states of every step, which of them are in the segment, and the goal.
Other arms (--arm): backprop (the same system, the ordinary end error through the chain with straight-through cells),
plain (an ordinary transformer of about the same size, no steps, no cells), random (random proposals, real choice),
exhaustive (every cut recomputed: the ceiling of the scheme), oracle (cuts at wrong steps to their true values = teacher
forcing; uses the truth, a diagnostic only), root (always accept: only the last step learns, from its own input).
  python rdreamer.py --check          CPU, seconds
  python rdreamer.py --summary DIR     tables (rd_* jobs)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import cells as C
import dreamer as DR
import nocheat as NC
from runlog import Log, code_version

FLOOR = 1e-3
ANALYSIS = ("dreamer", "random", "exhaustive", "oracle", "root")


# ============================================================================================ the system
VIEW = {"stream": False, "hide_ops": False, "own": None}


def set_view(args, W=None):
    VIEW["stream"], VIEW["hide_ops"] = args.view == "stream", bool(args.hide_ops)
    VIEW["own"] = None
    if args.view == "own":                     # step t sees only the inputs its own node reads (chains: = stream)
        own = torch.zeros(W.N, W.n_in, dtype=torch.bool, device=W.device)
        for t in range(W.N):
            for tag in W.refs[t].tolist():
                if tag < W.n_in:
                    own[t, tag] = True
        VIEW["own"] = own


def view_state(st, n_ops, P):
    """What the system sees: everything (default); --view stream: at step t only the next input in reading order (and
    x_0 at step 0) and op_t, so the chain of cells is the only way to carry results; --hide_ops 1: no ops at all."""
    if not (VIEW["stream"] or VIEW["hide_ops"] or VIEW["own"] is not None):
        return st
    st = dict(st)
    t, x, op = st["t"], st["x"], st["op"]
    if VIEW["own"] is not None:                # --view own: the node's own inputs and op only
        x = torch.where(VIEW["own"][t.clamp(max=VIEW["own"].shape[0] - 1)], x, torch.full_like(x, P))
        j = torch.arange(op.shape[1], device=op.device)[None]
        op = torch.where(j == t[:, None], op, torch.full_like(op, n_ops))
    if VIEW["stream"]:
        i = torch.arange(x.shape[1], device=x.device)[None]
        x = torch.where((i == t[:, None] + 1) | ((i == 0) & (t[:, None] == 0)), x, torch.full_like(x, P))
        j = torch.arange(op.shape[1], device=op.device)[None]
        op = torch.where(j == t[:, None], op, torch.full_like(op, n_ops))
    if VIEW["hide_ops"]:
        op = torch.full_like(op, n_ops)
    st["x"], st["op"] = x, op
    return st


LATIN = {}


def latin_tables(W, seed=4242):
    """(--ops_mode latin) A random Latin square per position: L_t[a, b] = pi3[(pi1[a] + pi2[b]) mod P]; for any fixed
    input each table is a permutation, so the answer cannot be guessed from the last inputs alone (1 / P), only through
    the whole chain. Fixed by the seed (the same tables in every run)."""
    key = (W.N, W.P, seed)
    if key not in LATIN:
        g = torch.Generator().manual_seed(seed)
        P = W.P
        a = torch.arange(P)
        tabs = []
        for _ in range(W.N):
            p1, p2, p3 = (torch.randperm(P, generator=g) for _ in range(3))
            tabs.append(p3[(p1[:, None] + p2[None, :]) % P])
        LATIN[key] = torch.stack(tabs)
    return LATIN[key].to(W.device)


def make_tasks(W, B, gen, n, args):
    """nocheat's tasks, or (--ops_mode fixed) every position with its own fixed table (op_t = t mod O): a chain of
    different functions that each step must learn for itself (with --hide_ops 1 nothing says which); --ops_mode latin:
    the same with random Latin squares (chains only)."""
    mode = getattr(args, "ops_mode", "random")
    if mode == "latin":
        dev = W.device
        L = latin_tables(W)
        x = torch.randint(0, W.P, (B, W.n_in), generator=gen, device=dev)
        truth = torch.zeros(B, W.N, dtype=torch.long, device=dev)
        z = x[:, 0]
        for t in range(W.N):
            z = L[t][z, x[:, t + 1]]
            truth[:, t] = z
        ops = (torch.arange(W.N, device=dev) % W.O)[None].expand(B, -1).contiguous()
        act = (torch.arange(W.N, device=dev)[None] < n).long().expand(B, -1)
        return {"x": x, "op": ops, "act": act, "truth": truth}
    if mode != "fixed":
        return NC.make_tasks(W, B, gen, n)
    dev = W.device
    ops = (torch.arange(W.N, device=dev) % W.O)[None].expand(B, -1).contiguous()
    t = W.tasks(B, gen, W.N, ops=ops)
    act = (torch.arange(W.N, device=dev)[None] < n).long().expand(B, -1)
    return {"x": t["val"][:, :W.n_in], "op": t["op"], "act": act, "truth": t["truth"]}


def sys_step(actor, st, k, soft=None, soft_stamp=None):
    """One step of the system: the router's top-k experts mixed by the renormalised router weights (k = 1: the old
    single expert). Value logits (R, P), writer logits (R, S), router logits (R, E)."""
    rl, el, wl = DR.sys_act(actor, view_state(st, actor.trunk.n_ops, actor.trunk.val.num_embeddings - 1), soft,
                            soft_stamp)
    top = rl.topk(min(k, rl.shape[-1]), -1)
    g = top.values.softmax(-1)
    sel = el.gather(1, top.indices[..., None].expand(-1, -1, el.shape[-1]))
    return (g[..., None] * sel).sum(1), wl, rl


def new_view(W, S, task, n, args):
    """R runs: cells before each step (cv, cs: (R, n + 1, S); index n = after the last step), the system's value and
    cell distributions (p, q), the decisions written (v, c) and whether they were forced (f)."""
    R, dev = task["x"].shape[0], task["x"].device
    val, stamp = NC.start_cells(W, S, task, args)
    return {"cv": val[:, None].repeat(1, n + 1, 1), "cs": stamp[:, None].repeat(1, n + 1, 1),
            "p": torch.zeros(R, n, W.P, device=dev), "q": torch.zeros(R, n, S, device=dev),
            "v": torch.zeros(R, n, dtype=torch.long, device=dev), "c": torch.zeros(R, n, dtype=torch.long, device=dev),
            "f": torch.zeros(R, n, dtype=torch.bool, device=dev)}


def run_seg(W, S, actor, task, view, a, b, n, args, counter=None):
    """The real system computes steps a..b (per row) from the cells before step a; the view is written in place."""
    if a.shape[0] == 0:
        return view
    o = NC.off(args)
    for s in range(int(a.min()), int(b.max()) + 1):
        idx = ((a <= s) & (s <= b)).nonzero().squeeze(1)
        if idx.numel() == 0:
            continue
        st = NC.state(NC.sub(task, idx), view["cv"][idx, s], view["cs"][idx, s], s, n)
        lg, wl, _ = sys_step(actor, st, args.topk)
        v, c = lg.argmax(-1), wl.argmax(-1)
        ar = torch.arange(idx.numel(), device=idx.device)
        nv, ns = view["cv"][idx, s].clone(), view["cs"][idx, s].clone()
        nv[ar, c] = v
        ns[ar, c] = s + o
        view["p"][idx, s], view["q"][idx, s] = lg.softmax(-1), wl.softmax(-1)
        view["v"][idx, s], view["c"][idx, s], view["f"][idx, s] = v, c, False
        view["cv"][idx, s + 1], view["cs"][idx, s + 1] = nv, ns
        if counter is not None:
            counter["sys_steps"] += idx.numel()
    return view


def run_soft(W, S, actor, task, val, stamp, a, b, n, args, rl_gen=None):
    """Steps a..b again with straight-through cells (forward = the greedy run from these cells, so a loss at step b
    reaches the experts of the earlier steps of the segment). Value and writer logits of step b. rl_gen (--writer_rl):
    the writer's cells are drawn instead of taken greedily; also returns the drawn cells' log p and the writer's
    entropy (for REINFORCE on the writer)."""
    R, dev = a.shape[0], a.device
    P, o = W.P, NC.off(args)
    ar = torch.arange(R, device=dev)
    soft = F.one_hot(val, P + 1).float()
    out_l, out_w = torch.zeros(R, P, device=dev), torch.zeros(R, S, device=dev)
    lq, ent = torch.zeros(R, device=dev), torch.zeros(R, device=dev)
    for s in range(int(a.min()), int(b.max()) + 1):
        on = (a <= s) & (s <= b)
        lg, wl, _ = sys_step(actor, NC.state(task, val, stamp, s, n), args.topk, soft)
        end = (b == s)[:, None]
        out_l, out_w = torch.where(end, lg, out_l), torch.where(end, wl, out_w)
        v, c = lg.argmax(-1), wl.argmax(-1)
        if rl_gen is not None:
            lw = F.log_softmax(wl, -1)
            c = gumbel_top(lw.detach(), 1, rl_gen)[:, 0]
            mid = on & (s < b)                      # the last step's cell does not matter
            lq = lq + torch.where(mid, lw[ar, c], torch.zeros_like(lq))
            ent = ent + torch.where(mid, -(lw.exp() * lw).sum(-1), torch.zeros_like(ent))
        p = F.pad(lg.softmax(-1), (0, 1))
        new = soft.clone()
        new[ar, c] = F.one_hot(v, P + 1).float() + p - p.detach()
        soft = torch.where(on[:, None, None], new, soft)
        nv, ns = val.clone(), stamp.clone()
        nv[ar, c] = v
        ns[ar, c] = s + o
        val, stamp = torch.where(on[:, None], nv, val), torch.where(on[:, None], ns, stamp)
    if rl_gen is not None:
        return out_l, out_w, lq, ent
    return out_l, out_w


def st_write(soft, sst, lg, wl, stamp_new, soft_writer):
    """Straight-through write of step's value into its cell: forward = the greedy value written into the greedy cell
    (with the new stamp); backward through the value's probabilities and, with soft_writer, the writer's."""
    p = F.pad(lg.softmax(-1), (0, soft.shape[-1] - lg.shape[-1]))
    vv = F.one_hot(lg.argmax(-1), soft.shape[-1]).float() + p - p.detach()
    ww = F.one_hot(wl.argmax(-1), wl.shape[-1]).float()
    if soft_writer:
        q = wl.softmax(-1)
        ww = ww + q - q.detach()
    ns = F.one_hot(stamp_new, sst.shape[-1]).float()
    return soft * (1 - ww[..., None]) + ww[..., None] * vv[:, None], sst * (1 - ww[..., None]) + ww[..., None] * ns[:, None]


def st_chain(W, S, actor, task, n, args, copy=None):
    """Gradient arms with straight-through writes (st_write). copy None (--arm backprop --soft_writer 1): one run
    through the real system, the error at the answer reaches every step through the later steps = gradient descent,
    the writer included. copy given (--arm dgrad): for every step t a run from the real state before t (taken from the
    system's greedy run), step t by the real system, the later steps by the Dreamer's copy with its parameters fixed;
    so the error reaches step t only through the copy, the system is never differentiated through its own later steps.
    With an exact copy the gradients of the two are equal (check()). Returns the loss (summed over runs, mean over
    tasks) and the greedy run's final value logits."""
    B, dev = task["x"].shape[0], task["x"].device
    o, P = NC.off(args), W.P
    NS = actor.trunk.stamp.num_embeddings
    y = task["truth"][:, n - 1]
    val, stamp = NC.start_cells(W, S, task, args)
    ar = torch.arange(B, device=dev)
    if copy is None:
        soft, sst = F.one_hot(val, P + 1).float(), F.one_hot(stamp, NS).float()
        for s in range(n):
            lg, wl, _ = sys_step(actor, NC.state(task, val, stamp, s, n), args.topk, soft, sst)
            new = torch.full((B,), s + o, dtype=torch.long, device=dev)
            soft, sst = st_write(soft, sst, lg, wl, new, args.soft_writer)
            val, stamp = val.clone(), stamp.clone()
            c = wl.argmax(-1)
            val[ar, c], stamp[ar, c] = lg.argmax(-1), new
        return F.cross_entropy(lg, y), lg
    vals, stamps = [], []
    with torch.no_grad():                         # the real greedy run: the state before every step
        for s in range(n):
            vals.append(val)
            stamps.append(stamp)
            lg0, wl, _ = sys_step(actor, NC.state(task, val, stamp, s, n), args.topk)
            val, stamp = val.clone(), stamp.clone()
            c = wl.argmax(-1)
            val[ar, c], stamp[ar, c] = lg0.argmax(-1), s + o
    R = B * n
    tk = NC.rep(task, n)                          # row b * n + t starts at step t
    tt = torch.arange(n, device=dev).repeat(B)
    val, stamp = torch.stack(vals, 1).reshape(R, S), torch.stack(stamps, 1).reshape(R, S)
    soft, sst = F.one_hot(val, P + 1).float(), F.one_hot(stamp, NS).float()
    ar = torch.arange(R, device=dev)
    for q in copy.parameters():
        q.requires_grad_(False)
    try:
        for s in range(n):
            lg, wl = torch.zeros(R, P, device=dev), torch.zeros(R, S, device=dev)
            for model, idx in ((actor, (tt == s).nonzero()[:, 0]), (copy, (tt < s).nonzero()[:, 0])):
                if idx.numel():
                    l_, w_, _ = sys_step(model, NC.state(NC.sub(tk, idx), val[idx], stamp[idx], s, n), args.topk,
                                         soft[idx], sst[idx])
                    lg, wl = lg.index_put((idx,), l_), wl.index_put((idx,), w_)
            on = tt <= s
            new = torch.full((R,), s + o, dtype=torch.long, device=dev)
            ns_, nst_ = st_write(soft, sst, lg, wl, new, args.soft_writer)
            soft, sst = torch.where(on[:, None, None], ns_, soft), torch.where(on[:, None, None], nst_, sst)
            c = wl.argmax(-1)
            nv, nst = val.clone(), stamp.clone()
            nv[ar, c], nst[ar, c] = lg.argmax(-1), new
            val, stamp = torch.where(on[:, None], nv, val), torch.where(on[:, None], nst, stamp)
    finally:
        for q in copy.parameters():
            q.requires_grad_(True)
    loss = F.cross_entropy(lg, y.repeat_interleave(n), reduction="sum") / B
    return loss, lg0


def copy_loss(W, S, actor, copy, task, n, args, gen):
    """The Dreamer's copy learns what the system does: the system's value and writer distributions on the states of
    its greedy run and (--copy_probe 1) on the same states with one cell's value changed at random (the Dreamer asking
    the system about inputs the run did not meet, forward only). Returns a function: the copy's KL now."""
    B, dev = task["x"].shape[0], task["x"].device
    o = NC.off(args)
    val, stamp = NC.start_cells(W, S, task, args)
    ar = torch.arange(B, device=dev)
    items = []
    with torch.no_grad():
        for s in range(n):
            states = [(val, stamp)]
            if args.copy_probe:
                pv = val.clone()
                cell = torch.randint(0, S, (B,), generator=gen, device=dev)
                pv[ar, cell] = torch.randint(0, W.P, (B,), generator=gen, device=dev)
                states.append((pv, stamp))
            for v_, s_ in states:
                st = NC.state(task, v_, s_, s, n)
                lg, wl, _ = sys_step(actor, st, args.topk)
                items.append((st, F.log_softmax(lg, -1), F.log_softmax(wl, -1)))
            lg, wl, _ = sys_step(actor, NC.state(task, val, stamp, s, n), args.topk)
            val, stamp = val.clone(), stamp.clone()
            c = wl.argmax(-1)
            val[ar, c], stamp[ar, c] = lg.argmax(-1), s + o

    def kl():
        tot = 0.0
        for st, tv, tw in items:
            lg, wl, _ = sys_step(copy, st, args.topk)
            tot = tot + F.kl_div(F.log_softmax(lg, -1), tv, log_target=True, reduction="batchmean") \
                + F.kl_div(F.log_softmax(wl, -1), tw, log_target=True, reduction="batchmean")
        return tot / len(items)
    return kl


def want_loss(W, S, actor, task, n, args):
    """--arm want: the Dreamer explains the answer's error backwards by asking the system questions, forward only; no
    derivative through the system, no copy of it. The wish of a step = for each value it could output (and, with
    --soft_writer 1, each cell it could write into) how much better the rest of the run would go, compared with what
    it does now, weighted by how it gives them now (p * (A - mean_p A)). The last step wishes the answer:
    one_hot(answer) - p. For an earlier step s, an alternative (a value v into its cell; or its value into another cell,
    the chosen cell keeping its old content) is a change of one or two cells right after s; every later step r that
    still sees the changed cell (until a step overwrites it) is asked what it would output from that state, and the
    change of its output, measured against r's own wish (sum_v w_r(v) (log p_r'(v) - log p_r(v)), the same for its
    writer), is added up: A(alternative). Later steps' actions are kept as in the run (first order across steps,
    exact within a step). Each step then moves its own output towards its wish at its own state (the expert's own
    learning; the states are fixed). For experts that are tables this is gradient descent's direction exactly
    (toy_free.py); here every step is a transformer, so within a step the answer to the question is exact instead of a
    first-order expansion. Returns the loss (mean over tasks) and the greedy run's final value logits."""
    B, dev = task["x"].shape[0], task["x"].device
    o, P = NC.off(args), W.P
    y = task["truth"][:, n - 1]
    ar = torch.arange(B, device=dev)
    writer = bool(args.soft_writer)
    val, stamp = NC.start_cells(W, S, task, args)
    vals, stamps, lps, lqs, vs, cs = [], [], [], [], [], []
    with torch.no_grad():
        for s in range(n):                        # the real run
            vals.append(val)
            stamps.append(stamp)
            lg, wl, _ = sys_step(actor, NC.state(task, val, stamp, s, n), args.topk)
            lps.append(F.log_softmax(lg, -1))
            lqs.append(F.log_softmax(wl, -1))
            v, c = lg.argmax(-1), wl.argmax(-1)
            vs.append(v)
            cs.append(c)
            val, stamp = val.clone(), stamp.clone()
            val[ar, c], stamp[ar, c] = v, s + o
        wv = [torch.zeros(B, P, device=dev) for _ in range(n)]
        wc = [torch.zeros(B, S, device=dev) for _ in range(n)]
        wv[n - 1] = F.one_hot(y, P).float() - lps[n - 1].exp()
        cell_worth = [None] * n
        A_ = P + (S if writer else 0)
        tk = NC.rep(task, A_)                     # row b * A_ + a: task b, alternative a
        rows = torch.arange(B * A_, device=dev)
        for s in range(n - 2, -1, -1):            # from the end: later wishes are known when needed
            k1 = [cs[s][:, None].expand(B, P)]    # values: v into the chosen cell
            v1 = [torch.arange(P, device=dev)[None].expand(B, P)]
            if writer:                            # cells: the chosen value into cell c
                k1.append(torch.arange(S, device=dev)[None].expand(B, S))
                v1.append(vs[s][:, None].expand(B, S))
            k1, v1 = torch.cat(k1, 1).reshape(-1), torch.cat(v1, 1).reshape(-1)
            st1 = torch.full_like(k1, s + o)
            m2 = torch.zeros(B, A_, dtype=torch.bool, device=dev)
            if writer:                            # ... and then the chosen cell keeps its old content
                m2[:, P:] = torch.arange(S, device=dev)[None] != cs[s][:, None]
            m2 = m2.reshape(-1)
            k2 = cs[s].repeat_interleave(A_)
            v2, st2 = vals[s][ar, cs[s]].repeat_interleave(A_), stamps[s][ar, cs[s]].repeat_interleave(A_)
            alive1, alive2 = torch.ones_like(m2), m2.clone()
            eff = torch.zeros(B * A_, device=dev)
            for r in range(s + 1, n):
                vr, sr = vals[r].repeat_interleave(A_, 0).clone(), stamps[r].repeat_interleave(A_, 0).clone()
                vr[rows[alive1], k1[alive1]], sr[rows[alive1], k1[alive1]] = v1[alive1], st1[alive1]
                vr[rows[alive2], k2[alive2]], sr[rows[alive2], k2[alive2]] = v2[alive2], st2[alive2]
                lg, wl, _ = sys_step(actor, NC.state(tk, vr, sr, r, n), args.topk)
                d = (wv[r].repeat_interleave(A_, 0) * (F.log_softmax(lg, -1) - lps[r].repeat_interleave(A_, 0))).sum(-1)
                if writer:
                    d = d + (wc[r].repeat_interleave(A_, 0) * (F.log_softmax(wl, -1)
                                                               - lqs[r].repeat_interleave(A_, 0))).sum(-1)
                eff = eff + d
                over = cs[r].repeat_interleave(A_)    # step r writes this cell: a change there ends
                alive1, alive2 = alive1 & (k1 != over), alive2 & (k2 != over)
            eff = eff.view(B, A_)
            p = lps[s].exp()
            wv[s] = p * (eff[:, :P] - (p * eff[:, :P]).sum(-1, keepdim=True))
            if writer:
                q = lqs[s].exp()
                wc[s] = q * (eff[:, P:] - (q * eff[:, P:]).sum(-1, keepdim=True))
                cell_worth[s] = eff[:, P:]
        if writer and args.shapley and n > 2:     # joint effects of the writers: Shapley over candidate changes
            cand, phi = shapley_writers(W, S, actor, task, n, args, vs, cs, wv, wc, lps, lqs)
            for s in range(n - 1):
                A = cell_worth[s].clone()
                A[ar, cand[:, s]] = phi[:, s]
                q = lqs[s].exp()
                wc[s] = q * (A - (q * A).sum(-1, keepdim=True))
    loss = 0.0
    for s in range(n):                            # each step towards its wish, at its own (fixed) state
        lg, wl, _ = sys_step(actor, NC.state(task, vals[s], stamps[s], s, n), args.topk)
        loss = loss - (wv[s] * F.log_softmax(lg, -1)).sum() - (wc[s] * F.log_softmax(wl, -1)).sum()
    return loss / B, lps[n - 1]


def shapley_writers(W, S, actor, task, n, args, vs, cs, wv, wc, lps, lqs):
    """--shapley M (with --arm want --soft_writer 1): the writers' alternatives can matter only together (tree7: two
    later writers destroy the two values a node needs; moving one of them alone changes little), which the one-at-a-
    time worth misses. Each step s < n - 1 proposes one other cell (drawn from its writer without its current cell);
    for M random orders of these proposals per task, the run is replayed with the proposals of a growing coalition
    applied (values and the other cells as in the run), and every step is asked what it would output on its replayed
    state, measured against its wish (as in want_loss); a proposal's Shapley value = its mean marginal worth over the
    orders. Returns (proposals (B, n - 1), Shapley values (B, n - 1))."""
    B, dev = task["x"].shape[0], task["x"].device
    o, m, M = NC.off(args), n - 1, args.shapley
    ar = torch.arange(B, device=dev)
    g = torch.Generator(device=dev).manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,))))
    cand = []
    for s in range(m):
        q = lqs[s].exp().clone()
        q[ar, cs[s]] = 0
        cand.append(torch.multinomial(q / q.sum(-1, keepdim=True).clamp_min(1e-12) + 1e-12, 1, generator=g)[:, 0])
    cand = torch.stack(cand, 1)                                           # (B, m)
    order = torch.rand(B, M, m, generator=g, device=dev).argsort(-1)       # (B, M, m): who joins when
    rank = order.argsort(-1)                                              # (B, M, m): when each one joins
    member = rank[:, :, None, :] <= torch.arange(m, device=dev)[None, None, :, None]   # (B, M, prefix i, player)
    K = M * m
    worth = torch.zeros(B, K, device=dev)
    step = max(1, 4096 // K)                                              # tasks per chunk: memory stays bounded
    for b0 in range(0, B, step):
        bs = torch.arange(b0, min(B, b0 + step), device=dev)
        mem = member[bs].reshape(-1, m)
        tk = NC.rep(NC.sub(task, bs), K)
        val, stamp = NC.start_cells(W, S, tk, args)
        rows = torch.arange(len(bs) * K, device=dev)
        rep_ = lambda t_: t_[bs].repeat_interleave(K, 0)
        acc = torch.zeros(len(bs) * K, device=dev)
        for r in range(n):
            lg, wl, _ = sys_step(actor, NC.state(tk, val, stamp, r, n), args.topk)
            acc = acc + (rep_(wv[r]) * (F.log_softmax(lg, -1) - rep_(lps[r]))).sum(-1) \
                + (rep_(wc[r]) * (F.log_softmax(wl, -1) - rep_(lqs[r]))).sum(-1)
            if r < n - 1:
                c = torch.where(mem[:, r], rep_(cand[:, r]), rep_(cs[r]))
                val, stamp = val.clone(), stamp.clone()
                val[rows, c], stamp[rows, c] = rep_(vs[r]), r + o
        worth[bs] = acc.view(len(bs), K)
    worth = worth.view(B, M, m)                                           # after the coalition of the first i + 1
    before = torch.cat([torch.zeros(B, M, 1, device=dev), worth[:, :, :-1]], -1)
    marginal = worth - before                                             # of the player that joined at position i
    phi = torch.zeros(B, m, device=dev).scatter_add_(1, order.reshape(B, M * m), marginal.reshape(B, M * m)) / M
    return cand, phi


# ============================================================================================ segments
def take(nodes, idx):
    return {k: ({kk: vv[idx] for kk, vv in v.items()} if isinstance(v, dict) else v[idx] if torch.is_tensor(v) else v)
            for k, v in nodes.items()}


def cat_nodes(parts):
    parts = [p for p in parts if p is not None and p["a"].shape[0] > 0]
    if not parts:
        return None
    out = {}
    for k, v in parts[0].items():
        if isinstance(v, dict):
            out[k] = {kk: torch.cat([p[k][kk] for p in parts], 0) for kk in v}
        elif torch.is_tensor(v):
            out[k] = torch.cat([p[k] for p in parts], 0)
        else:
            out[k] = v
    return out


def roots(W, S, actor, task, n, args, counter):
    """The system's run of each task = a root segment 0..n-1 with the right answer as its goal."""
    B, dev = task["x"].shape[0], task["x"].device
    view = new_view(W, S, task, n, args)
    z = torch.zeros(B, dtype=torch.long, device=dev)
    run_seg(W, S, actor, task, view, z, z + n - 1, n, args, counter)
    zc = torch.zeros(B, S, dtype=torch.long, device=dev)
    return {"task": task, "view": view, "a": z, "b": z + n - 1, "gt": z.clone(), "gv": task["truth"][:, n - 1].clone(),
            "gc": z.clone(), "gk": z.clone(), "gcv": zc, "gcs": zc.clone(), "root": torch.arange(B, device=dev), "parent": z - 1,
            "side": z - 1, "depth": 0}


def goal_cost(pb, qb, cv, cs, nodes, args):
    """Mismatch at a segment's end from step b's value and cell distributions (pb, qb) and the cells before step b.
    Answer goal: -log p(right answer). State goal: lam * (-log p of the changed part (the author: the expert for a
    value, the writer for a cell; --aspect both: both parts) + H if the other part's own choice is not the goal's +
    H per other cell that differs from the goal). Also the number of such hard differences."""
    ar = torch.arange(pb.shape[0], device=pb.device)
    lv = -torch.log(pb.gather(1, nodes["gv"][:, None]).squeeze(1).clamp(min=FLOOR))
    lc = -torch.log(qb.gather(1, nodes["gc"][:, None]).squeeze(1).clamp(min=FLOOR))
    diff = (cv != nodes["gcv"]) | (cs != nodes["gcs"])
    diff[ar, nodes["gc"]] = False
    coll = diff.float().sum(1)
    if args.aspect == "both":
        soft = lv + lc
    else:
        val = nodes["gk"] == 0
        soft = torch.where(val, lv, lc)
        coll = coll + torch.where(val, qb.argmax(-1) != nodes["gc"], pb.argmax(-1) != nodes["gv"]).float()
    return torch.where(nodes["gt"] == 0, lv, args.lam * (soft + args.collateral * coll)), coll


def _producers(p, c, b, S):
    """For the cells before step b: the value distribution of the step that wrote each cell (R, S, P) and whether a
    step wrote it at all (R, S); p: (R, n, P) per-step value distributions, c: (R, n) cells written."""
    R, n, P = p.shape
    cells = torch.arange(S, device=p.device)[None]
    prod = torch.zeros(R, S, P, device=p.device, dtype=p.dtype)
    has = torch.zeros(R, S, dtype=torch.bool, device=p.device)
    for s in range(n):
        sel = (c[:, s, None] == cells) & (s < b)[:, None]
        prod = torch.where(sel[..., None], p[:, s, None, :], prod)
        has = has | sel
    return prod, has


def state_diff(pb, qb, before, want, prod, has):
    """The author's whole-state mismatch, measured from the system's own distributions: -log of the chance that
    step b leaves exactly the wanted cells. Step b writes one value into one cell c: its cost -log q(c) - log p(want[c]);
    every other cell that differs from the wanted state must come from the step that wrote it: -log p_that(want).
    The costs of the possible cells c are combined as -log sum exp(-cost) (the writer learns towards each cell as much
    as it explains). A cell no step wrote cannot change: -log 1e-3 (the only constant; it keeps the log finite)."""
    P = pb.shape[-1]
    empty = want >= P                                     # no step writes 'empty': that cell cannot come out right
    wi = want.clamp(max=P - 1)
    never = torch.full_like(qb, -math.log(FLOOR))
    lq = -torch.log(qb.clamp(min=FLOOR))                                            # (R, S)
    lp = torch.where(empty, never, -torch.log(pb.gather(1, wi).clamp(min=FLOOR)))   # step b writes want[c] into c
    d = before != want
    e = torch.where(has & ~empty, -torch.log(prod.gather(2, wi[..., None]).squeeze(-1).clamp(min=FLOOR)), never)
    e = torch.where(d, e, torch.zeros_like(e))
    m = lq + lp + e.sum(1, keepdim=True) - e
    return -torch.logsumexp(-m, 1)


def wanted(nodes):
    """The wanted cells after step b of a state goal: the cells before the cut with the cut's write."""
    w = nodes["gcv"].clone()
    w[torch.arange(w.shape[0], device=w.device), nodes["gc"]] = nodes["gv"]
    return w


def cost_acc(nodes, args):
    """Cost of accepting each segment: its mismatch at the end, in nats (see goal_cost; --diff state: state_diff)."""
    view, b = nodes["view"], nodes["b"]
    ar = torch.arange(b.shape[0], device=b.device)
    if args.diff == "state":
        prod, has = _producers(view["p"], view["c"], b, view["q"].shape[-1])
        lv = -torch.log(view["p"][ar, b].gather(1, nodes["gv"][:, None]).squeeze(1).clamp(min=FLOOR))
        st = state_diff(view["p"][ar, b], view["q"][ar, b], view["cv"][ar, b], wanted(nodes), prod, has)
        return torch.where(nodes["gt"] == 0, lv, args.lam * st), torch.zeros_like(lv)
    return goal_cost(view["p"][ar, b], view["q"][ar, b], view["cv"][ar, b], view["cs"][ar, b], nodes, args)


def decode_action(idx, P, S):
    """Action index -> (step t, kind 0 value / 1 cell, choice). Index 0 = accept (not decoded)."""
    j = (idx - 1).clamp(min=0)
    t, r = j // (P + S), j % (P + S)
    kind = (r >= P).long()
    return t, kind, torch.where(kind == 0, r, r - P)


def action_mask(a, b, cur_v, cur_c, P, S):
    """Valid actions (R, 1 + n * (P + S)): accept; at a step t with a <= t < b another value or another cell."""
    R, n = cur_v.shape
    dev = a.device
    s = torch.arange(n, device=dev)[None]
    ok = (s >= a[:, None]) & (s < b[:, None])
    mv = ok[..., None] & (torch.arange(P, device=dev)[None, None] != cur_v[..., None])
    mc = ok[..., None] & (torch.arange(S, device=dev)[None, None] != cur_c[..., None])
    return torch.cat([torch.ones(R, 1, dtype=torch.bool, device=dev), torch.cat([mv, mc], -1).flatten(1)], 1)


def dig_ok(side, args):
    """Which segments may be cut: --dig both, or only left parts / only right parts (and the roots)."""
    if args.dig == "left":
        return side != 1
    if args.dig == "right":
        return side != 0
    return torch.ones_like(side, dtype=torch.bool)


def children(W, S, actor, nodes, rows, t, kind, ch, n, args, counter):
    """The two parts of the cut (t, kind, ch) of the segments nodes[rows]; the right part is recomputed for real."""
    task = {k: v[rows] for k, v in nodes["task"].items()}
    view = {k: v[rows] for k, v in nodes["view"].items()}
    ar = torch.arange(rows.shape[0], device=rows.device)
    cell = torch.where(kind == 1, ch, view["c"][ar, t])
    value = torch.where(kind == 0, ch, view["v"][ar, t])
    common = {"task": task, "root": nodes["root"][rows], "parent": rows, "depth": nodes["depth"] + 1}
    left = dict(common, view=view, a=nodes["a"][rows], b=t, gt=torch.ones_like(t), gv=value, gc=cell, gk=kind,
                gcv=view["cv"][ar, t].clone(), gcs=view["cs"][ar, t].clone(), side=torch.zeros_like(t))
    rv = {k: v.clone() for k, v in view.items()}
    rv["v"][ar, t], rv["c"][ar, t], rv["f"][ar, t] = value, cell, True
    nv, ns = rv["cv"][ar, t].clone(), rv["cs"][ar, t].clone()
    nv[ar, cell] = value
    ns[ar, cell] = t + NC.off(args)
    rv["cv"][ar, t + 1], rv["cs"][ar, t + 1] = nv, ns
    b = nodes["b"][rows]
    run_seg(W, S, actor, task, rv, t + 1, b, n, args, counter)
    right = dict(common, view=rv, a=t + 1, b=b, gt=nodes["gt"][rows], gv=nodes["gv"][rows], gc=nodes["gc"][rows], gk=nodes["gk"][rows],
                 gcv=nodes["gcv"][rows], gcs=nodes["gcs"][rows], side=torch.ones_like(t))
    return left, right


def gumbel_top(logp, M, gen):
    """M draws without replacement from exp(logp) per row (-inf = not allowed); -1 where fewer are allowed."""
    u = torch.rand(logp.shape, generator=gen, device=logp.device).clamp(1e-9, 1 - 1e-9)
    top = (logp - torch.log(-torch.log(u))).topk(min(M, logp.shape[1]), -1)
    return torch.where(torch.isfinite(top.values), top.indices, torch.full_like(top.indices, -1))


def propose(W, S, nodes, n, args, gen, mode, dr, cuttable, H, pure=False, greedy=True):
    """Candidate cuts per segment (R, M; -1 = none) and the mask of allowed cuts they were drawn from."""
    P = W.P
    R, dev = nodes["a"].shape[0], nodes["a"].device
    mask = action_mask(nodes["a"], nodes["b"], nodes["view"]["v"], nodes["view"]["c"], P, S)
    mask[~cuttable] = False
    if pure:                     # the Dreamer's own decision, accept included: its most likely action (the test) or a
        lg, _ = dr.policy(nodes, H)  # draw from its policy (--author 1 in learning)
        mask[~cuttable, 0] = True
        lg = lg.masked_fill(~mask, -1e9)
        if greedy:
            act = lg.argmax(1)
        else:                       # a draw from the policy with eps uniform; during the prefill uniform (all agreed)
            u = mask.float() / mask.float().sum(-1, keepdim=True).clamp(min=1)
            pi = u if not dr.active else (1 - args.eps) * F.softmax(lg, -1) + args.eps * u
            act = gumbel_top(torch.where(mask, torch.log(pi.clamp(min=1e-12)), torch.full_like(pi, -float("inf"))), 1, gen)[:, 0]
        full = mask.clone()
        mask[:, 0] = False
        if not greedy:
            mask = (mask, full, act)
        return torch.where(act > 0, act, torch.full_like(act, -1))[:, None], mask
    mask[:, 0] = False                           # accepting is always possible; it is not a candidate
    if mode == "exhaustive":
        idx = torch.arange(mask.shape[1], device=dev)[None].expand(R, -1)
        return torch.where(mask, idx, torch.full_like(idx, -1)), mask
    if mode == "oracle":                         # the first wrong step of the segment, to its true value
        truth = nodes["task"]["truth"][:, :n]
        s = torch.arange(n, device=dev)[None]
        wrong = (s >= nodes["a"][:, None]) & (s < nodes["b"][:, None]) & (nodes["view"]["v"] != truth) & cuttable[:, None]
        t = wrong.float().argmax(1)
        act = 1 + t * (P + S) + truth.gather(1, t[:, None]).squeeze(1)
        return torch.where(wrong.any(1), act, torch.full_like(act, -1))[:, None], mask
    ninf = torch.full(mask.shape, -float("inf"), device=dev)
    if mode == "dreamer" and H is not None:
        lg, _ = dr.policy(nodes, H)
        pi = F.softmax(lg.masked_fill(~mask, -1e9), -1)
        u = mask.float() / mask.float().sum(-1, keepdim=True).clamp(min=1)
        logp = torch.where(mask, torch.log(((1 - args.eps) * pi + args.eps * u).clamp(min=1e-12)), ninf)
    else:
        logp = torch.where(mask, torch.zeros(mask.shape, device=dev), ninf)
    return gumbel_top(logp, args.M, gen), mask


def eval_cuts(W, S, actor, nodes, cand, n, args, counter):
    """Every candidate cut recomputed for real: its parts, their costs and the cut's gain."""
    R, M = cand.shape
    m = cand > 0
    if not m.any():
        return None
    rows = torch.arange(R, device=cand.device)[:, None].expand(R, M)[m]
    acts = cand[m]
    lefts, rights = [], []
    for i in range(0, rows.numel(), args.chunk):
        t, kind, ch = decode_action(acts[i:i + args.chunk], W.P, S)
        lf, rt = children(W, S, actor, nodes, rows[i:i + args.chunk], t, kind, ch, n, args, counter)
        lefts.append(lf)
        rights.append(rt)
    left, right = cat_nodes(lefts), cat_nodes(rights)
    if counter is not None:
        counter["cands"] = counter.get("cands", 0) + rows.numel()
    cl, _ = cost_acc(left, args)
    cr, _ = cost_acc(right, args)
    flat = torch.full((R, M), -1, dtype=torch.long, device=cand.device)
    flat[m] = torch.arange(rows.numel(), device=cand.device)
    return {"rows": rows, "acts": acts, "left": left, "right": right, "cl": cl, "cr": cr, "flat": flat,
            "g": nodes["cost"][rows] - cl - cr - args.cut_cost}


def store_cuts(store, ev, n, args, gen):
    """A sample of the real recomputations for the world model: the parent run, the forced write, the new run."""
    K = ev["rows"].numel()
    room = args.wm_cuts - sum(x["t"].numel() for x in store["cuts"])
    if room <= 0:
        return
    k = torch.randperm(K, generator=gen, device=ev["rows"].device)[:room]
    lf, rt = ev["left"], ev["right"]
    store["cuts"].append({"task": {kk: v[k] for kk, v in lf["task"].items()}, "pview": {kk: v[k] for kk, v in lf["view"].items()},
                          "t": lf["b"][k], "ev": lf["gv"][k], "ec": lf["gc"][k], "b": rt["b"][k],
                          "cview": {kk: v[k] for kk, v in rt["view"].items()}, "n": n})


def analyse(W, S, actor, dr, task, n, args, gen, counter, mode, store=None, pure=False, greedy=True):
    """The real analysis of a batch (nothing learns here): the system's run (roots), then per level the candidate
    cuts of each segment, their real recomputation, and the segment's choice: the best cut by real gain (+ the critic's
    estimate of digging its parts) if above 0, else accept; the oracle and a pure Dreamer (the test, or --author 1:
    the Dreamer decides alone) take their action as it is."""
    nodes = roots(W, S, actor, task, n, args, counter)
    depth = 0 if mode == "root" else (n if mode == "oracle" else args.depth)
    use_dr = mode == "dreamer" and dr is not None and (dr.active or pure)
    levels = []
    for d in range(depth + 1):
        R, dev = nodes["a"].shape[0], nodes["a"].device
        nodes["cost"], nodes["coll"] = cost_acc(nodes, args)
        nodes["act"] = torch.zeros(R, dtype=torch.long, device=dev)
        nodes["kid_l"] = torch.full((R,), -1, dtype=torch.long, device=dev)
        nodes["kid_r"] = nodes["kid_l"].clone()
        levels.append(nodes)
        cuttable = (nodes["b"] > nodes["a"]) & dig_ok(nodes["side"], args)
        if d == depth or not cuttable.any():
            break
        H = dr.states(nodes, n) if use_dr else None
        cand, mask = propose(W, S, nodes, n, args, gen, mode, dr, cuttable, H, pure, greedy)
        if isinstance(mask, tuple):                      # the author's variant: its decisions, for learning on reality
            mask, full, act = mask
            if store is not None and dr.active:
                store.setdefault("dec", {})[d] = {"H": H, "inp": dr.inputs(nodes), "mask": full, "act": act, "ok": cuttable}
        ev = eval_cuts(W, S, actor, nodes, cand, n, args, counter)
        if ev is None:
            break
        if store is not None:
            store_cuts(store, ev, n, args, gen)
            if use_dr and args.actor_real:
                g = torch.full(cand.shape, float("nan"), device=dev)
                g[cand > 0] = ev["g"]
                store["real"].append({"H": H, "inp": dr.inputs(nodes), "mask": mask, "cand": cand, "g": g})
        if mode == "oracle" or pure:
            chosen = cand[:, 0] > 0
            j = torch.zeros(R, dtype=torch.long, device=dev)
        else:
            score = ev["g"] + (dr.lookahead(ev, H, n) if use_dr and args.lookahead else 0.0)
            sc = torch.full(cand.shape, -float("inf"), device=dev)
            sc[cand > 0] = score
            best, j = sc.max(1)
            chosen = best > 0
        if not chosen.any():
            break
        k = ev["flat"][torch.arange(R, device=dev), j][chosen]
        nc = k.numel()
        nodes["act"][chosen] = ev["acts"][k]
        nodes["kid_l"][chosen] = torch.arange(nc, device=dev)
        nodes["kid_r"][chosen] = nc + torch.arange(nc, device=dev)
        nodes = cat_nodes([take(ev["left"], k), take(ev["right"], k)])
    return levels


def prune(levels, args, on=True):
    """Bottom-up: each segment's best cost; a cut stays only if its parts cost less than accepting (on), else the
    segment accepts. Returns the leaves (indices per level)."""
    for d in reversed(range(len(levels))):
        L = levels[d]
        opt, cut = L["cost"].clone(), L["act"] > 0
        keep = cut.clone()
        if cut.any():
            nx = levels[d + 1]
            alt = nx["opt"][L["kid_l"].clamp(min=0)] + nx["opt"][L["kid_r"].clamp(min=0)] + args.cut_cost
            keep = cut & ((alt < opt) | (not on))
            opt = torch.where(keep, alt, opt)
        L["keep"], L["opt"] = keep, opt
    leaves, alive = [], torch.ones_like(levels[0]["keep"])
    for d, L in enumerate(levels):
        leaves.append((alive & ~L["keep"]).nonzero().squeeze(1))
        if d + 1 < len(levels):
            nxt = torch.zeros_like(levels[d + 1]["keep"])
            k = alive & L["keep"]
            nxt[L["kid_l"][k]] = True
            nxt[L["kid_r"][k]] = True
            alive = nxt
    return leaves


def teach_loss(W, S, actor, levels, leaves, n, args, B, counter):
    """Every leaf teaches the step at its end towards its goal (the value; and the cell for a state goal) from that
    step's own input (--teach local), or through its own segment's steps with straight-through cells (--teach chain:
    the author's earlier 'all', against the no-gradient principle, for comparison)."""
    L = cat_nodes([take(levels[d], idx) for d, idx in enumerate(leaves) if idx.numel()])
    if L is None:
        return None, {}
    ar = torch.arange(L["a"].shape[0], device=L["a"].device)
    a, b = L["a"], L["b"]
    if args.teach == "local":
        lg, wl, _ = sys_step(actor, NC.state(L["task"], L["view"]["cv"][ar, b], L["view"]["cs"][ar, b], b, n), args.topk)
        counter["sys_steps"] += ar.numel()
    else:
        lg, wl = run_soft(W, S, actor, L["task"], L["view"]["cv"][ar, a], L["view"]["cs"][ar, a], a, b, n, args)
        counter["sys_steps"] += int((b - a + 1).sum())
    st = L["gt"] == 1
    if args.diff == "state":                       # every step up to b on its recorded input (no gradient between steps)
        pl, ql = [], []
        for s in range(n):
            lgs, wls, _ = sys_step(actor, NC.state(L["task"], L["view"]["cv"][:, s], L["view"]["cs"][:, s], s, n), args.topk)
            pl.append(lgs.softmax(-1))
            ql.append(wls.softmax(-1))
        counter["sys_steps"] += ar.numel() * n
        pa, qa = torch.stack(pl, 1), torch.stack(ql, 1)
        lv = -torch.log(pa[ar, b].gather(1, L["gv"][:, None]).squeeze(1).clamp(min=FLOOR))
        prod, has = _producers(pa, L["view"]["c"], b, S)
        sd = state_diff(pa[ar, b], qa[ar, b], L["view"]["cv"][ar, b], wanted(L), prod, has)
        loss = torch.where(st, sd, lv).sum()
        return loss / B, {"leaves": ar.numel() / B, "state_leaves": float(st.sum()) / B,
                          "leaf_len": float((b - a + 1).float().mean())}
    mv = ~st | (L["gk"] == 0) | (args.aspect == "both")
    mc = st & ((L["gk"] == 1) | (args.aspect == "both"))
    loss = F.cross_entropy(lg[mv], L["gv"][mv], reduction="sum") if mv.any() else lg.sum() * 0.0
    if mc.any():
        loss = loss + F.cross_entropy(wl[mc], L["gc"][mc], reduction="sum")
    return loss / B, {"leaves": ar.numel() / B, "state_leaves": float(st.sum()) / B,
                      "leaf_len": float((b - a + 1).float().mean())}


# ============================================================================================ the Dreamer
class WorldModel(nn.Module):
    """Learned simulator of the system's computation (Hafner's RSSM, deterministic like the greedy system). h_s sums up
    the task and the whole computation up to step s: prior h_s+1 = f(h_s, attention over the task, step s's forced
    write if any); posterior h_s = g(prior h_s, what step s saw and did). Heads decode a step: the cells before it,
    its value and cell distributions, its decisions."""

    def __init__(self, W, S, args):
        super().__init__()
        d, P, N, O = args.dd, W.P, W.N, W.O
        self.P, self.S, self.N, self.d = P, S, N, d
        self.full = args.wm_obs == "full"
        self.typ = nn.Embedding(2, d)
        self.pos = nn.Embedding(max(W.n_in, N), d)
        self.xv, self.opv, self.actv = nn.Embedding(P, d), nn.Embedding(O + 1, d), nn.Embedding(2, d)
        self.enc = nn.ModuleList([NC.Block(d, args.heads) for _ in range(args.dl)])
        self.enc_ln = nn.LayerNorm(d)
        self.step = nn.Embedding(N + 1, d)
        self.cells = nn.Linear(S * (P + 1 + N + 2), d)
        self.pin, self.qin = nn.Linear(P, d), nn.Linear(S, d)
        self.vin, self.cin, self.fin = nn.Embedding(P, d), nn.Embedding(S, d), nn.Embedding(2, d)
        self.ev, self.ec = nn.Embedding(P, d), nn.Embedding(S, d)
        self.enone = nn.Parameter(torch.zeros(d))
        self.att_q, self.att_kv = nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.trans = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.post = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.init = nn.Linear(d, d)
        self.h_ln = nn.LayerNorm(d)
        self.sizes = [S * (P + 1), S * (N + 2), P, S, P, S]
        self.dec = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, sum(self.sizes)))

    def memory(self, task):
        x, op = task["x"], task["op"]
        T, pos = self.typ.weight, self.pos.weight
        h = torch.cat([self.xv(x) + pos[:x.shape[1]] + T[0], self.opv(op) + self.actv(task["act"]) + pos[:op.shape[1]] + T[1]], 1)
        for blk in self.enc:
            h = blk(h)
        return self.enc_ln(h)

    def obs(self, view, s):
        """What step s saw and did (--wm_obs old: only its decisions and whether they were forced)."""
        e = self.vin(view["v"][:, s]) + self.cin(view["c"][:, s]) + self.fin(view["f"][:, s].long())
        if self.full:
            cells = torch.cat([F.one_hot(view["cv"][:, s], self.P + 1).flatten(1),
                               F.one_hot(view["cs"][:, s], self.N + 2).flatten(1)], 1).float()
            e = e + self.cells(cells) + self.pin(view["p"][:, s]) + self.qin(view["q"][:, s])
        return e

    def transition(self, h, s, M, ev, ec, forced):
        """Prior of step s + 1 (s: (R,)) from the state of step s and step s's forced write (where forced)."""
        u = self.h_ln(h) + self.step(s + 1) + torch.where(forced[:, None], self.ev(ev) + self.ec(ec), self.enone[None])
        k, v = self.att_kv(M).chunk(2, -1)
        att = torch.softmax((k @ self.att_q(u)[:, :, None]).squeeze(-1) / math.sqrt(self.d), -1)
        return h + self.trans(u + (att[:, :, None] * v).sum(1))

    def filter(self, task, view, n):
        """Posterior and prior states of every step of real runs (R, n, d), and the task memory."""
        M = self.memory(task)
        R, dev = M.shape[0], M.device
        h = self.init(M.mean(1)) + self.step(torch.zeros(R, dtype=torch.long, device=dev))
        posts, priors = [], []
        for s in range(n):
            priors.append(h)
            hp = h + self.post(torch.cat([self.h_ln(h), self.obs(view, s)], -1))
            posts.append(hp)
            if s + 1 < n:
                h = self.transition(hp, torch.full((R,), s, dtype=torch.long, device=dev), M, view["v"][:, s],
                                    view["c"][:, s], view["f"][:, s])
        return torch.stack(posts, 1), torch.stack(priors, 1), M

    def rollout(self, Hs, M, t, ev, ec, b):
        """States after forcing the write (ev, ec) at step t (per row): the prior rolled from step t to b; the
        other steps kept."""
        R, n, _ = Hs.shape
        out = [Hs[:, s] for s in range(n)]
        for s in range(int(t.min()), int(b.max())):
            m = (s >= t) & (s < b)
            if not m.any():
                continue
            ss = torch.full((R,), s, dtype=torch.long, device=Hs.device)
            out[s + 1] = torch.where(m[:, None], self.transition(out[s], ss, M, ev, ec, t == s), out[s + 1])
        return torch.stack(out, 1)

    def decode(self, H):
        """Heads on states (R, n, d): cell values (R, n, S, P + 1), stamps (R, n, S, N + 2), value logits (R, n, P),
        cell logits (R, n, S), decisions written: value (R, n, P), cell (R, n, S)."""
        cv, cs, p, q, v, c = self.dec(H).split(self.sizes, -1)
        sh = H.shape[:-1]
        return cv.reshape(*sh, self.S, self.P + 1), cs.reshape(*sh, self.S, self.N + 2), p, q, v, c


class Head(nn.Module):
    """Actor and critic: a small transformer over the world model's states of every step (marked before / inside /
    end / after the segment) and a goal token (kind, value, cell, goal cells, end step, depth)."""

    def __init__(self, W, S, args):
        super().__init__()
        d, P, N = args.dd, W.P, W.N
        self.P, self.S, self.N = P, S, N
        self.seg, self.step = nn.Embedding(4, d), nn.Embedding(N, d)
        self.gt, self.gv, self.gc, self.gk = nn.Embedding(2, d), nn.Embedding(P, d), nn.Embedding(S, d), nn.Embedding(2, d)
        self.gcells = nn.Linear(S * (P + 1 + N + 2), d)
        self.depth = nn.Embedding(N + 2, d)
        self.inp = nn.Linear(d, d)
        self.blocks = nn.ModuleList([NC.Block(d, args.heads) for _ in range(args.hl)])
        self.ln = nn.LayerNorm(d)
        self.pi, self.acc, self.vf = nn.Linear(d, P + S), nn.Linear(d, 1), nn.Linear(d, 1)
        if not args.author:                                          # mine: at the start accept ~ as likely as all cuts
            nn.init.constant_(self.acc.bias, math.log(N * (P + S)))

    def forward(self, H, a, b, gt, gv, gc, gk, gcv, gcs, depth):
        n = H.shape[1]
        s = torch.arange(n, device=H.device)[None]
        seg = torch.where(s < a[:, None], 0, torch.where(s < b[:, None], 1, torch.where(s == b[:, None], 2, 3)))
        tok = self.inp(H) + self.seg(seg) + self.step.weight[:n][None]
        cells = torch.cat([F.one_hot(gcv, self.P + 1).flatten(1), F.one_hot(gcs, self.N + 2).flatten(1)], 1).float()
        goal = self.gt(gt) + self.gv(gv) + self.step(b) + self.depth(depth.clamp(max=self.N + 1))
        goal = goal + (gt == 1).float()[:, None] * (self.gc(gc) + self.gk(gk) + self.gcells(cells))
        x = torch.cat([goal[:, None], tok], 1)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        return torch.cat([self.acc(x[:, 0]), self.pi(x[:, 1:]).flatten(1)], 1), self.vf(x[:, 0]).squeeze(-1)


class Proposal(nn.Module):
    """(--em 1) The Dreamer's proposal of explanations: per step, corrections to the system's own value and cell
    logits, read from the world model's state (the task and the whole run so far), the step and the right answer.
    It starts at zero, so the first proposal is the system's own distribution."""

    def __init__(self, W, S, args):
        super().__init__()
        d = args.dd
        self.P = W.P
        self.step, self.ans = nn.Embedding(W.N, d), nn.Embedding(W.P, d)
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, W.P + S))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, t, y):
        out = self.net(h + self.step.weight[t][None] + self.ans(y))
        return out[:, :self.P], out[:, self.P:]


class Dreamer(nn.Module):
    def __init__(self, W, S, args):
        super().__init__()
        self.wm, self.head = WorldModel(W, S, args), Head(W, S, args)
        self.prop = Proposal(W, S, args)
        self.P, self.S = W.P, S
        self.active = False                       # proposals by the actor (after the prefill)

    @staticmethod
    def inputs(nodes):
        dep = torch.full_like(nodes["a"], nodes["depth"])
        return nodes["a"], nodes["b"], nodes["gt"], nodes["gv"], nodes["gc"], nodes["gk"], nodes["gcv"], nodes["gcs"], dep

    def states(self, nodes, n):
        return self.wm.filter(nodes["task"], nodes["view"], n)[0]

    def policy(self, nodes, H):
        return self.head(H, *self.inputs(nodes))

    def lookahead(self, ev, H, n):
        """The critic's estimate of what digging each part of each candidate could still gain (>= 0)."""
        out = []
        for i in range(0, ev["rows"].numel(), 4096):
            sl = slice(i, i + 4096)
            lf, rt = take(ev["left"], sl), take(ev["right"], sl)
            vl = self.head(H[ev["rows"][sl]], *self.inputs(lf))[1]
            vr = self.head(self.states(rt, n), *self.inputs(rt))[1]
            out.append(vl.clamp(min=0) + vr.clamp(min=0))
        return torch.cat(out)


def obs_loss(dec, view, steps):
    """Decoded steps against the real ones (steps: (R, n) which count): cells, distributions, decisions."""
    cv, cs, p, q, v, c = dec
    m = steps
    n = m.shape[1]
    if not m.any():
        return p.sum() * 0.0
    loss = F.cross_entropy(cv[m].flatten(0, 1), view["cv"][:, :n][m].flatten())
    loss = loss + F.cross_entropy(cs[m].flatten(0, 1), view["cs"][:, :n][m].flatten())
    loss = loss - (view["p"][m] * F.log_softmax(p[m], -1)).sum(-1).mean()
    loss = loss - (view["q"][m] * F.log_softmax(q[m], -1)).sum(-1).mean()
    return loss + F.cross_entropy(v[m], view["v"][m]) + F.cross_entropy(c[m], view["c"][m])


def wm_loss(dr, rb, cb):
    """World model on real data: reconstruction from the posterior and prediction from the prior along real runs;
    on real cuts, the prior rolled from the changed step must predict the recomputed steps."""
    wm = dr.wm
    posts, priors, _ = wm.filter(rb["task"], rb["view"], rb["n"])
    allm = torch.ones(posts.shape[:2], dtype=torch.bool, device=posts.device)
    lr = obs_loss(wm.decode(posts), rb["view"], allm)
    lp = obs_loss(wm.decode(priors), rb["view"], allm)
    out = {"wm_rec": lr.item(), "wm_pred": lp.item()}
    loss = lr + lp
    if cb is not None:
        n = cb["n"]
        p2, _, M2 = wm.filter(cb["task"], cb["pview"], n)
        H2 = wm.rollout(p2, M2, cb["t"], cb["ev"], cb["ec"], cb["b"])
        s = torch.arange(n, device=H2.device)[None]
        lc = obs_loss(wm.decode(H2), cb["cview"], (s > cb["t"][:, None]) & (s <= cb["b"][:, None]))
        out["wm_cut"] = lc.item()
        loss = loss + lc
    return loss, out


def imag_cost(dec, nodes, args):
    """Cost of accepting each imagined segment, from the decoded states (as cost_acc on real runs)."""
    cv, cs, p, q, v, c = dec
    b = nodes["b"]
    ar = torch.arange(b.shape[0], device=b.device)
    if args.diff == "state":
        pa = p.softmax(-1)
        prod, has = _producers(pa, c.argmax(-1), b, q.shape[-1])
        lv = -torch.log(pa[ar, b].gather(1, nodes["gv"][:, None]).squeeze(1).clamp(min=FLOOR))
        st = state_diff(pa[ar, b], q[ar, b].softmax(-1), cv[ar, b].argmax(-1), wanted(nodes), prod, has)
        return torch.where(nodes["gt"] == 0, lv, args.lam * st)
    return goal_cost(p[ar, b].softmax(-1), q[ar, b].softmax(-1), cv[ar, b].argmax(-1), cs[ar, b].argmax(-1), nodes, args)[0]


def imagine(dr, rb, args):
    """Actor and critic on imagined trees from real root runs (the world model fixed): a cut = the prior rolled from
    the changed step; reward of a cut = cost(accept) - cost(parts) - cut_cost; return = the reward plus the parts'
    returns; REINFORCE with the critic as baseline."""
    wm, P, S = dr.wm, dr.P, dr.S
    n, task = rb["n"], rb["task"]
    dev = task["x"].device
    with torch.no_grad():
        H, _, M = wm.filter(task, rb["view"], n)
    R = H.shape[0]
    z = torch.zeros(R, dtype=torch.long, device=dev)
    zc = torch.zeros(R, S, dtype=torch.long, device=dev)
    nodes = {"H": H, "M": M, "a": z, "b": z + n - 1, "gt": z.clone(), "gv": task["truth"][:, n - 1].clone(),
             "gc": z.clone(), "gk": z.clone(), "gcv": zc, "gcs": zc.clone(), "depth": 0, "side": z - 1}
    levels = []
    for d in range(args.depth + 1):
        R = nodes["a"].shape[0]
        with torch.no_grad():
            dec = wm.decode(nodes["H"])
            cost = imag_cost(dec, nodes, args)
        logits, V = dr.head(nodes["H"], *dr.inputs(nodes))
        L = {"cost": cost, "V": V, "act": torch.zeros(R, dtype=torch.long, device=dev),
             "kid_l": torch.full((R,), -1, dtype=torch.long, device=dev), "logp": torch.zeros(R, device=dev),
             "ent": torch.zeros(R, device=dev), "choose": torch.zeros(R, dtype=torch.bool, device=dev)}
        L["kid_r"] = L["kid_l"].clone()
        levels.append(L)
        ok = (nodes["b"] > nodes["a"]) & dig_ok(nodes["side"], args)
        if d == args.depth or not ok.any():
            break
        mask = action_mask(nodes["a"], nodes["b"], dec[4].argmax(-1), dec[5].argmax(-1), P, S)
        mask[~ok, 1:] = False
        dist = torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))
        act = torch.where(ok, dist.sample(), torch.zeros_like(nodes["a"]))
        L["logp"] = torch.where(ok, dist.log_prob(act), torch.zeros_like(V))
        L["ent"] = torch.where(ok, dist.entropy(), torch.zeros_like(V))
        L["choose"], L["act"] = ok, act
        rows = (act > 0).nonzero().squeeze(1)
        if rows.numel() == 0:
            break
        t, kind, ch = decode_action(act[rows], P, S)
        cell = torch.where(kind == 1, ch, dec[5][rows, t].argmax(-1))
        value = torch.where(kind == 0, ch, dec[4][rows, t].argmax(-1))
        K = rows.numel()
        L["kid_l"][rows] = torch.arange(K, device=dev)
        L["kid_r"][rows] = K + torch.arange(K, device=dev)
        Hs, Ms, b = nodes["H"][rows], nodes["M"][rows], nodes["b"][rows]
        with torch.no_grad():
            Hr = wm.rollout(Hs, Ms, t, value, cell, b)
        one = torch.ones_like(t)
        left = {"H": Hs, "M": Ms, "a": nodes["a"][rows], "b": t, "gt": one, "gv": value, "gc": cell, "gk": kind,
                "gcv": dec[0][rows, t].argmax(-1), "gcs": dec[1][rows, t].argmax(-1), "depth": d + 1, "side": 0 * one}
        right = {"H": Hr, "M": Ms, "a": t + 1, "b": b, "gt": nodes["gt"][rows], "gv": nodes["gv"][rows],
                 "gc": nodes["gc"][rows], "gk": nodes["gk"][rows], "gcv": nodes["gcv"][rows], "gcs": nodes["gcs"][rows],
                 "depth": d + 1, "side": one}
        nodes = cat_nodes([left, right])
    for d in reversed(range(len(levels))):
        L = levels[d]
        G = torch.zeros_like(L["cost"])
        cut = L["act"] > 0
        if cut.any():
            nx = levels[d + 1]
            kl, kr = L["kid_l"][cut], L["kid_r"][cut]
            G[cut] = L["cost"][cut] - nx["cost"][kl] - nx["cost"][kr] - args.cut_cost + nx["G"][kl] + nx["G"][kr]
        L["G"] = G
    V, G = torch.cat([L["V"] for L in levels]), torch.cat([L["G"] for L in levels])
    ch, lp, en = (torch.cat([L[k] for L in levels]) for k in ("choose", "logp", "ent"))
    lc = ((V - G) ** 2).mean()
    la = -((G - V).detach() * lp)[ch].mean() - args.ent * en[ch].mean() if ch.any() else 0.0 * lc
    root = levels[0]
    return la + lc, {"imag_return": float(root["G"].mean()), "imag_root_cut": float((root["act"] > 0).float().mean()),
                     "imag_entropy": float(en[ch].mean().detach()) if ch.any() else 0.0, "critic_err": float(lc.detach())}


def tree_returns(levels, args):
    """Return of each real decision: 0 for accept; for a cut, cost(accept) - cost(left) - cost(right) - cut_cost plus
    the returns of the parts (as they were decided)."""
    out = [None] * len(levels)
    for d in reversed(range(len(levels))):
        L = levels[d]
        G = torch.zeros_like(L["cost"])
        cut = L["act"] > 0
        if cut.any():
            kl, kr = L["kid_l"][cut], L["kid_r"][cut]
            nx, gn = levels[d + 1], out[d + 1]
            G[cut] = L["cost"][cut] - nx["cost"][kl] - nx["cost"][kr] - args.cut_cost + gn[kl] + gn[kr]
        out[d] = G
    return out


def real_tree_loss(dr, levels, dec, args):
    """(--author 1) The Dreamer learns from the real results of its own decisions: REINFORCE with the critic as
    baseline on the real returns, and the critic towards them."""
    G = tree_returns(levels, args)
    la, lc, cnt = 0.0, 0.0, 0
    for d, it in dec.items():
        lg, V = dr.head(it["H"], *it["inp"])
        logp = F.log_softmax(lg.masked_fill(~it["mask"], -1e9), -1)
        ok = it["ok"]
        if not ok.any():
            continue
        lpa = logp.gather(1, it["act"][:, None]).squeeze(1)
        ent = -(logp.exp() * logp).sum(-1)
        la = la - ((G[d] - V).detach() * lpa)[ok].sum() - args.ent * ent[ok].sum()
        lc = lc + ((V - G[d]) ** 2)[ok].sum()
        cnt += int(ok.sum())
    return (la + lc) / max(cnt, 1)


def real_actor_loss(dr, items):
    """(--actor_real) The actor also learns from the real gains of the cuts it proposed: REINFORCE with the mean of
    the segment's candidates as baseline."""
    tot, cnt = 0.0, 0
    for it in items:
        lg, _ = dr.head(it["H"], *it["inp"])
        lp = F.log_softmax(lg.masked_fill(~it["mask"], -1e9), -1).gather(1, it["cand"].clamp(min=0))
        ok = it["cand"] > 0
        g = torch.nan_to_num(it["g"])
        base = (g * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True).clamp(min=1)
        tot = tot - ((g - base) * lp * ok).sum()
        cnt += int(ok.sum())
    return tot / max(cnt, 1)


# ============================================================================================ the fix: many weighted runs
def em_runs(W, S, actor, dr, task, n, args, gen, counter, force=True):
    """K runs per task drawn step by step (the fix of the critique: learn from the distribution of explanations, every
    step paying its own -log p). Proposal: the system's own distributions (--arm em), or half the Dreamer's proposal
    (its corrections to the system's logits from the world model's state and the right answer) and half the system's
    own distribution, so it can never go blind (--arm dreamer --em 1). force: the last step says the right answer;
    weight of a run = p(run, answer) / q(run), normalised over the task's K runs (self-normalised importance sampling;
    with the system as proposal the weight is just p(answer | run)). force False: free runs (REINFORCE, dreams)."""
    K = args.K_em
    tk = NC.rep(task, K)
    R, dev = tk["x"].shape[0], tk["x"].device
    ar = torch.arange(R, device=dev)
    o = NC.off(args)
    y = tk["truth"][:, n - 1]
    view = new_view(W, S, tk, n, args)
    logw = torch.zeros(R, device=dev)
    logv = torch.zeros(R, device=dev)              # the same without the answer's factor: p(run) / q(run)
    lq = []
    use = dr is not None
    eps = args.eps_em if force else 0.0
    if use:
        with torch.no_grad():
            M = dr.wm.memory(tk)
            h = dr.wm.init(M.mean(1)) + dr.wm.step(torch.zeros(R, dtype=torch.long, device=dev))
    for t in range(n):
        val, stamp = view["cv"][:, t], view["cs"][:, t]
        with torch.no_grad():
            lg, wl, _ = sys_step(actor, NC.state(tk, val, stamp, t, n), args.topk)
            lpv, lpc = F.log_softmax(lg, -1), F.log_softmax(wl, -1)
        counter["sys_steps"] += R
        if force and t == n - 1:
            v, c = y, wl.argmax(-1)
            logw = logw + lpv[ar, y]
        else:
            qv, qc = lpv, lpc
            if use and force:
                dv, dc = dr.prop(h, t, y)
                qdv, qdc = F.log_softmax(lpv + dv, -1), F.log_softmax(lpc + dc, -1)
                qv = torch.logaddexp(qdv.detach() + math.log(0.5), lpv + math.log(0.5))
                qc = torch.logaddexp(qdc.detach() + math.log(0.5), lpc + math.log(0.5))
            if eps > 0:                            # a share of uniform choices: the runs never all become the same
                qv = torch.logaddexp(qv + math.log(1 - eps), torch.full_like(qv, math.log(eps / qv.shape[-1])))
                qc = torch.logaddexp(qc + math.log(1 - eps), torch.full_like(qc, math.log(eps / qc.shape[-1])))
            v = gumbel_top(qv, 1, gen)[:, 0]
            c = gumbel_top(qc, 1, gen)[:, 0]
            if use and force:
                lq.append(qdv[ar, v] + qdc[ar, c])
            cell_p = -math.log(qc.shape[-1]) if args.cell_prior == "uniform" else lpc[ar, c]
            step_ratio = lpv[ar, v] - qv[ar, v] + cell_p - qc[ar, c]
            logw = logw + step_ratio
            logv = logv + step_ratio
        view["p"][:, t], view["q"][:, t] = lpv.exp(), lpc.exp()
        view["v"][:, t], view["c"][:, t] = v, c
        view["f"][:, t] = (v != lg.argmax(-1)) | (c != wl.argmax(-1))
        nv, ns = val.clone(), stamp.clone()
        nv[ar, c] = v
        ns[ar, c] = t + o
        view["cv"][:, t + 1], view["cs"][:, t + 1] = nv, ns
        if use and force and t + 1 < n:
            with torch.no_grad():
                hp = h + dr.wm.post(torch.cat([dr.wm.h_ln(h), dr.wm.obs(view, t)], -1))
                h = dr.wm.transition(hp, torch.full((R,), t, dtype=torch.long, device=dev), M, v, c, view["f"][:, t])
    w = torch.softmax(logw.view(-1, K), 1).flatten()
    v_ = torch.softmax(logv.view(-1, K), 1).flatten()
    return {"task": tk, "view": view, "w": w, "v": v_, "logw": logw, "lq": torch.stack(lq, 1).sum(1) if lq else None,
            "K": K}


def run_logp(W, S, actor, runs, n, args, last_cell=False, parts=False):
    """Each step's own log p of what the run chose, on the run's own input (no gradient between steps): (R, n);
    parts: the value and the cell parts separately."""
    tk, view = runs["task"], runs["view"]
    ar = torch.arange(tk["x"].shape[0], device=tk["x"].device)
    outv, outc = [], []
    for t in range(n):
        lg, wl, _ = sys_step(actor, NC.state(tk, view["cv"][:, t], view["cs"][:, t], t, n), args.topk)
        lv = F.log_softmax(lg, -1)[ar, view["v"][:, t]]
        outv.append(lv)
        outc.append(F.log_softmax(wl, -1)[ar, view["c"][:, t]] if t < n - 1 or last_cell else torch.zeros_like(lv))
    lv, lc = torch.stack(outv, 1), torch.stack(outc, 1)
    return (lv, lc) if parts else lv + lc


def em_loss(W, S, actor, runs, n, args, B, counter):
    """The system learns every step of every run towards what the run chose (the M-step of importance-weighted EM: on
    average the gradient of log p(right answer)). The middle steps learn with w - v (--center 1): the run's weight
    minus its weight without the answer, i.e. how much the answer favours this run; v estimates the zero-mean part of
    the gradient (its expectation under the system is 0), so the estimate stays the same on average, but when the
    answer favours no run the middle steps get nothing instead of sharpening towards their own random choices (what
    collapsed exp 14). The last step learns the answer with w.
    --cell_prior uniform: the weights count the cell choices against a uniform prior instead of the system's own writer
    (whose habits, formed while a choice did not matter yet, would otherwise veto every run that writes elsewhere:
    exp 17, tree7 seed 0), and the cells learn with w: towards where the runs that explain the answer wrote, and towards
    uniform where nothing is favoured (w - v there would sharpen the writer away from uniform)."""
    counter["sys_steps"] += runs["w"].numel() * n
    lv, lc = run_logp(W, S, actor, runs, n, args, parts=True)
    w = runs["w"]
    cw = (w - runs["v"]) if args.center else w
    cwc = w if args.cell_prior == "uniform" else cw
    return -((cw * lv[:, :n - 1].sum(1)).sum() + (cwc * lc[:, :n - 1].sum(1)).sum() + (w * lv[:, n - 1]).sum()) / B


def reinforce_loss(W, S, actor, task, n, args, gen, B, counter):
    """REINFORCE: K free runs per task, reward 1 if the answer is right, the task's mean reward as the baseline; every
    step's own log p (no gradient between steps): the gradient-free competitor."""
    runs = em_runs(W, S, actor, None, task, n, args, gen, counter, force=False)
    r = (runs["view"]["v"][:, n - 1] == runs["task"]["truth"][:, n - 1]).float()
    adv = r - r.view(-1, runs["K"]).mean(1).repeat_interleave(runs["K"])
    counter["sys_steps"] += r.numel() * n
    lp = run_logp(W, S, actor, runs, n, args, last_cell=True).sum(1)
    ent = 0.0
    if args.rl_ent > 0:                           # the usual entropy bonus, so the policy does not freeze at once
        tk, view = runs["task"], runs["view"]
        for t in range(n):
            lg, wl, _ = sys_step(actor, NC.state(tk, view["cv"][:, t], view["cs"][:, t], t, n), args.topk)
            for z in (lg, wl):
                lz = F.log_softmax(z, -1)
                ent = ent - (lz.exp() * lz).sum(-1).mean()
    return -(adv * lp).sum() / (B * runs["K"]) - args.rl_ent * ent, float(r.mean())


def sleep_loss(W, S, actor, dr, task, n, args, gen, counter):
    """The Dreamer learns from dreams: free runs of the system; each ends in its own answer y', so the whole run is an
    exact example of 'a run that leads to y'' and the proposal learns to reproduce it given y' (wake-sleep's sleep
    phase: the proposal tends to the system's own p(run | task, answer))."""
    runs = em_runs(W, S, actor, None, task, n, args, gen, counter, force=False)
    tk, view = runs["task"], runs["view"]
    ys = view["v"][:, n - 1]
    ar = torch.arange(ys.shape[0], device=ys.device)
    with torch.no_grad():
        _, priors, _ = dr.wm.filter(tk, view, n)
    tot = 0.0
    for t in range(n - 1):
        dv, dc = dr.prop(priors[:, t], t, ys)
        lpv, lpc = torch.log(view["p"][:, t].clamp(min=1e-12)), torch.log(view["q"][:, t].clamp(min=1e-12))
        tot = tot - (F.log_softmax(lpv + dv, -1)[ar, view["v"][:, t]] + F.log_softmax(lpc + dc, -1)[ar, view["c"][:, t]]).mean()
    return tot


def ess(w, K):
    """Effective number of runs per task, 1 / sum w^2 (1..K)."""
    return float((1.0 / (w.view(-1, K) ** 2).sum(1)).mean())


# ============================================================================================ references
class Plain(nn.Module):
    """An ordinary transformer of about the system's size: reads the task (inputs, ops, which ops are asked) and gives
    the answer at once; no steps, no cells."""

    def __init__(self, W, args):
        super().__init__()
        d, P, O = args.d, W.P, W.O
        self.cls = nn.Parameter(torch.zeros(d))
        self.typ = nn.Embedding(3, d)
        self.pos = nn.Embedding(max(W.n_in, W.N), d)
        self.xv, self.opv, self.actv = nn.Embedding(P, d), nn.Embedding(O + 1, d), nn.Embedding(2, d)
        self.blocks = nn.ModuleList([NC.Block(d, args.heads) for _ in range(args.plain_layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, P)

    def forward(self, task):
        x, op = task["x"], task["op"]
        if VIEW["hide_ops"]:
            op = torch.full_like(op, self.opv.num_embeddings - 1)
        T, pos = self.typ.weight, self.pos.weight
        h = torch.cat([(self.cls + T[0])[None, None].expand(x.shape[0], 1, -1), self.xv(x) + pos[:x.shape[1]] + T[1],
                       self.opv(op) + self.actv(task["act"]) + pos[:op.shape[1]] + T[2]], 1)
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.ln(h[:, 0]))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================================ tests
def corr(x, y):
    if x.numel() < 3 or float(x.std()) == 0 or float(y.std()) == 0:
        return None
    return round(float(torch.corrcoef(torch.stack([x.float(), y.float()]))[0, 1]), 4)


def evaluate(W, S, actor, args, dev, n):
    tg = torch.Generator(device=dev).manual_seed(4321)
    task = make_tasks(W, args.test, tg, n, args)
    with torch.no_grad():
        view = roots(W, S, actor, task, n, args, None)["view"]
    per = [round(float((view["v"][:, t] == task["truth"][:, t]).float().mean()), 3) for t in range(n)]
    dep = []
    if getattr(args, "dep", 0):                     # intervention: another value at step t -> does the answer change?
        with torch.no_grad():
            rt = roots(W, S, actor, task, n, args, None)
            R = rt["a"].shape[0]
            rows = torch.arange(R, device=dev)
            for t in range(n - 1):
                ch = (rt["view"]["v"][:, t] + 1 + torch.randint(0, W.P - 1, (R,), generator=tg, device=dev)) % W.P
                _, right = children(W, S, actor, rt, rows, torch.full((R,), t, device=dev), torch.zeros(R, dtype=torch.long, device=dev),
                                    ch, n, args, None)
                dep.append(round(float((right["view"]["v"][:, n - 1] != rt["view"]["v"][:, n - 1]).float().mean()), 3))
    o = NC.off(args)
    lost = torch.zeros(view["v"].shape[0], dtype=torch.bool, device=dev)
    for t in range(1, n):                           # writing over a value that a later node still reads
        ar = torch.arange(view["v"].shape[0], device=dev)
        s = view["cs"][ar, t, view["c"][:, t]] - o
        need = torch.tensor([[(W.n_in + j) in W.needed_after[t] for j in range(W.N)] for _ in range(1)], device=dev)[0]
        ok = (s >= 0) & (s < W.N)
        lost |= ok & need[s.clamp(0, W.N - 1)] & (s < t)
    return {"n": n, "success": round(float((view["v"][:, n - 1] == task["truth"][:, n - 1]).float().mean()), 4),
            "step_acc": per, "answer_depends_on_step": dep, "needed_value_overwritten": round(float(lost.float().mean()), 4)}


def wm_probe(W, S, actor, dr, task, n, args, gen):
    """Imagined against real, on 4 random cuts per root: the cost of the recomputed right part, and the root's own
    accept cost."""
    rt = roots(W, S, actor, task, n, args, None)
    rt["cost"], _ = cost_acc(rt, args)
    H, _, M = dr.wm.filter(task, rt["view"], n)
    out = {"imag_root_corr": corr(imag_cost(dr.wm.decode(H), rt, args), rt["cost"])}
    if n < 2:
        return out
    mask = action_mask(rt["a"], rt["b"], rt["view"]["v"], rt["view"]["c"], W.P, S)
    mask[:, 0] = False
    logp = torch.where(mask, torch.zeros(mask.shape, device=mask.device), torch.full(mask.shape, -float("inf"), device=mask.device))
    ev = eval_cuts(W, S, actor, rt, gumbel_top(logp, 4, gen), n, args, None)
    rows = ev["rows"]
    t = ev["left"]["b"]
    Hr = dr.wm.rollout(H[rows], M[rows], t, ev["left"]["gv"], ev["left"]["gc"], ev["right"]["b"])
    out["imag_real_corr"] = corr(imag_cost(dr.wm.decode(Hr), ev["right"], args), ev["cr"])
    out["imag_gain_corr"] = corr(rt["cost"][rows] - imag_cost(dr.wm.decode(Hr), ev["right"], args), ev["g"])
    return out


def analysis_test(W, S, actor, dr, args, dev, n, mode):
    """The analysis on fresh tasks with nothing learning (the author's test of the Dreamer): the Dreamer's own
    decisions (its most likely action, accept included; no check by reality, no pruning), or the reference's own rule.
    Measured: the error explained (root cost - tree cost), wrong answers fixed by the tree's corrected chain, whether the
    root's cut hits the first wrong step and its true value, and (Dreamer) imagined against real."""
    tg = torch.Generator(device=dev).manual_seed(99)
    task = make_tasks(W, args.test_tasks, tg, n, args)
    pure = mode == "dreamer"
    with torch.no_grad():
        levels = analyse(W, S, actor, dr, task, n, args, tg, {"sys_steps": 0}, mode, pure=pure)
        prune(levels, args, on=bool(args.prune) and not pure and mode != "oracle")
        r0 = levels[0]
        B = r0["a"].shape[0]
        truth = task["truth"][:, :n]
        wrong = r0["view"]["v"][:, n - 1] != truth[:, n - 1]
        cur, done = torch.arange(B, device=dev), torch.zeros(B, dtype=torch.bool, device=dev)
        ans = r0["view"]["v"][:, n - 1].clone()
        for d, L in enumerate(levels):                       # the answer leaf: down the kept right parts
            keep = L["keep"][cur]
            fin = ~keep & ~done
            ans[fin] = L["view"]["v"][cur[fin], n - 1]
            done |= fin
            if d + 1 < len(levels):
                cur = torch.where(keep & ~done, L["kid_r"][cur].clamp(min=0), torch.zeros_like(cur))
        t, kind, ch = decode_action(r0["act"], W.P, S)
        cut = r0["keep"]
        first = (r0["view"]["v"] != truth).float().argmax(1)
        hit = cut & (t == first)
        hitv = hit & (kind == 0) & (ch == truth.gather(1, t[:, None]).squeeze(1))
        w = wrong.float()
        den = max(float(w.sum()), 1.0)
        out = {"err": round(float(r0["cost"].mean()), 4), "explained": round(float((r0["cost"] - r0["opt"]).mean()), 4),
               "root_cut": round(float(cut.float().mean()), 4), "wrong": round(float(w.mean()), 4),
               "fixed": round(float(((ans == truth[:, n - 1]).float() * w).sum()) / den, 4),
               "hit_step": round(float((hit.float() * w).sum()) / den, 4),
               "hit_value": round(float((hitv.float() * w).sum()) / den, 4)}
        if dr is not None:
            out.update(wm_probe(W, S, actor, dr, task, n, args, tg))
    return out


# ============================================================================================ learning
class Tasks:
    """Fresh batches, or (--group G) a pool of G tasks gone through --rounds times before a new one (the author's
    option 2: a large group, many passes of the Dreamer, the weights learning at once)."""

    def __init__(self, W, args, gen, dev):
        self.W, self.args, self.gen, self.dev = W, args, gen, dev
        self.pool, self.pos, self.n = None, 0, 1

    def next(self, n_act):
        a, W = self.args, self.W
        if not a.group:
            n = int(torch.randint(1, n_act + 1, (1,), generator=self.gen, device=self.dev)) if a.curriculum else W.N
            return make_tasks(W, a.batch, self.gen, n, a), n
        if self.pool is None or self.pos >= a.group * a.rounds:
            self.n = int(torch.randint(1, n_act + 1, (1,), generator=self.gen, device=self.dev)) if a.curriculum else W.N
            self.pool, self.pos = make_tasks(W, a.group, self.gen, self.n, a), 0
        i = self.pos % a.group
        self.pos += a.batch
        return NC.sub(self.pool, torch.arange(i, i + a.batch, device=self.dev)), self.n


def tree_stats(levels, leaves, n, P, S):
    r0 = levels[0]
    B = r0["a"].shape[0]
    kept = sum(int(L["keep"].sum()) for L in levels)
    vcut = sum(int((L["keep"] & (decode_action(L["act"], P, S)[1] == 0)).sum()) for L in levels) if kept else 0
    return {"base_success": float((r0["view"]["v"][:, n - 1] == r0["task"]["truth"][:, n - 1]).float().mean()),
            "root_err": float(r0["cost"].mean()), "tree_cost": float(r0["opt"].mean()),
            "explained": float((r0["cost"] - r0["opt"]).mean()), "cuts_chosen": sum(int((L["act"] > 0).sum()) for L in levels) / B,
            "cuts_kept": kept / B, "root_cut": float(r0["keep"].float().mean()), "levels": len(levels) - 1,
            "value_cut_share": vcut / max(kept, 1)}


def learn(args, W, log, dev, gen):
    if args.arm == "plain":
        return learn_plain(args, W, log, dev, gen)
    S = args.S
    actor = NC.Actor(W, S, args).to(dev)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    copy = copt = None
    if args.arm == "dgrad":                       # the Dreamer's copy of the system (its own weights, own optimizer)
        copy = NC.Actor(W, S, args).to(dev)
        copt = torch.optim.Adam(copy.parameters(), lr=args.lr)
    set_view(args, W)
    dr = Dreamer(W, S, args).to(dev) if args.arm == "dreamer" else None
    em = args.arm == "em" or (args.arm == "dreamer" and bool(args.em))
    if dr is not None:
        wopt = torch.optim.Adam(dr.wm.parameters(), lr=args.d_lr)
        hopt = torch.optim.Adam(dr.head.parameters(), lr=args.d_lr)
        popt = torch.optim.Adam(dr.prop.parameters(), lr=args.d_lr)
    log(f"parameters: system {n_params(actor)}" + (f", world model {n_params(dr.wm)}, actor-critic {n_params(dr.head)}" if dr else ""))
    n_act = 1 if args.curriculum else W.N
    src = Tasks(W, args, gen, dev)
    rbuf, cbuf = [], []
    counter = {"sys_steps": 0}
    curve, first, t0 = [], None, time.time()
    for step in range(1, args.updates + 1):
        task, n = src.next(n_act)
        B = task["x"].shape[0]
        stats = {"n": n}
        cands0 = counter.get("cands", 0)
        if args.arm == "backprop":
            z = torch.zeros(B, dtype=torch.long, device=dev)
            val, stamp = NC.start_cells(W, S, task, args)
            if args.soft_writer:                   # gradient descent with the writer in it (straight-through cell)
                loss, lg = st_chain(W, S, actor, task, n, args)
            elif args.writer_rl:                   # ordinary training + REINFORCE for the writer (drawn cells,
                lg, _, lq, ent = run_soft(W, S, actor, task, val, stamp, z, z + n - 1, n, args, rl_gen=gen)
                ce = F.cross_entropy(lg, task["truth"][:, n - 1], reduction="none")
                rew = -ce.detach()                 # reward = log p(right answer), the batch mean as baseline,
                loss = ce.mean() - ((rew - rew.mean()) * lq).mean() - args.rl_ent * ent.mean()   # entropy bonus
            else:
                lg, _ = run_soft(W, S, actor, task, val, stamp, z, z + n - 1, n, args)
                loss = F.cross_entropy(lg, task["truth"][:, n - 1])
            counter["sys_steps"] += B * n
            stats["base_success"] = float((lg.argmax(-1) == task["truth"][:, n - 1]).float().mean())
        elif args.arm == "want":                  # the Dreamer's wishes, by forward questions only
            loss, lg = want_loss(W, S, actor, task, n, args)
            counter["sys_steps"] += B * n * (1 + (W.P + S) * (n - 1) // 2)
            stats["base_success"] = float((lg.argmax(-1) == task["truth"][:, n - 1]).float().mean())
        elif args.arm == "dgrad":                 # the Dreamer's copy carries the error back to each step
            kl = copy_loss(W, S, actor, copy, task, n, args, gen)
            for _ in range(args.copy_steps):
                k_ = kl()
                copt.zero_grad(set_to_none=True)
                k_.backward()
                copt.step()
            stats["copy_kl"] = float(k_)
            loss, lg = st_chain(W, S, actor, task, n, args, copy)
            counter["sys_steps"] += B * n * (n + 1) // 2
            stats["base_success"] = float((lg.argmax(-1) == task["truth"][:, n - 1]).float().mean())
        elif args.arm == "reinforce":
            loss, stats["free_success"] = reinforce_loss(W, S, actor, task, n, args, gen, B, counter)
        elif em:                              # the fix: many runs per task, weighted, every step learns its choice
            runs = em_runs(W, S, actor, dr, task, n, args, gen, counter)
            loss = em_loss(W, S, actor, runs, n, args, B, counter)
            stats["ess"] = ess(runs["w"], runs["K"])
            stats["edited_steps"] = float(runs["view"]["f"][:, :n - 1].float().mean()) if n > 1 else 0.0
            if dr is not None:
                first_runs = torch.arange(0, runs["w"].numel(), runs["K"], device=dev)
                rbuf.append({"task": task, "view": {k: v[first_runs] for k, v in runs["view"].items()}, "n": n})
                del rbuf[:-args.buffer]
                lp_ = 0.0 * runs["w"].sum()
                if runs["lq"] is not None and args.qlearn in ("wake", "both"):     # the proposal learns the weighted
                    lp_ = lp_ - (runs["w"] * runs["lq"]).sum() / B                  # runs (reweighted wake-sleep)
                if args.qlearn in ("sleep", "both") and n > 1:                     # and from dreams
                    lp_ = lp_ + sleep_loss(W, S, actor, dr, task, n, args, gen, counter)
                if lp_.requires_grad:
                    popt.zero_grad(set_to_none=True)
                    lp_.backward()
                    torch.nn.utils.clip_grad_norm_(dr.prop.parameters(), 1.0)
                    popt.step()
                    stats["prop_loss"] = float(lp_)
        else:
            if dr is not None:
                dr.active = step > args.prefill
            store = {"cuts": [], "real": []} if dr is not None else None
            author = args.arm == "dreamer" and bool(args.author)
            with torch.no_grad():
                levels = analyse(W, S, actor, dr, task, n, args, gen, counter, args.arm, store, pure=author, greedy=False)
            leaves = prune(levels, args, on=bool(args.prune) and args.arm != "oracle" and not author)
            loss, ts = teach_loss(W, S, actor, levels, leaves, n, args, B, counter)
            stats.update(tree_stats(levels, leaves, n, W.P, S))
            stats["cands"] = (counter.get("cands", 0) - cands0) / B
            stats.update(ts)
            if dr is not None:
                rbuf.append({"task": task, "view": levels[0]["view"], "n": n})
                if store["cuts"]:
                    cb = {"task": {k: torch.cat([x["task"][k] for x in store["cuts"]]) for k in task},
                          "pview": {k: torch.cat([x["pview"][k] for x in store["cuts"]]) for k in levels[0]["view"]},
                          "cview": {k: torch.cat([x["cview"][k] for x in store["cuts"]]) for k in levels[0]["view"]},
                          "n": n}
                    for k in ("t", "ev", "ec", "b"):
                        cb[k] = torch.cat([x[k] for x in store["cuts"]])
                    cbuf.append(cb)
                del rbuf[:-args.buffer], cbuf[:-args.buffer]
        if loss is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            stats["sys_loss"] = loss.item()
        if dr is not None:                    # the world model on real data, then actor and critic in imagination
            for _ in range(args.wm_steps):
                rb = rbuf[int(torch.randint(0, len(rbuf), (1,), generator=gen, device=dev))]
                cb = cbuf[int(torch.randint(0, len(cbuf), (1,), generator=gen, device=dev))] if cbuf else None
                lw, wout = wm_loss(dr, rb, cb)
                wopt.zero_grad(set_to_none=True)
                lw.backward()
                torch.nn.utils.clip_grad_norm_(dr.wm.parameters(), 1.0)
                wopt.step()
            stats.update(wout)
            la = None
            if args.imagine and not em:
                rb = rbuf[int(torch.randint(0, len(rbuf), (1,), generator=gen, device=dev))]
                k = torch.randperm(rb["task"]["x"].shape[0], generator=gen, device=dev)[:args.imag_batch]
                la, iout = imagine(dr, {"task": NC.sub(rb["task"], k), "view": {kk: v[k] for kk, v in rb["view"].items()},
                                        "n": rb["n"]}, args)
                stats.update(iout)
            if args.actor_real and store is not None and store["real"]:
                lr_ = real_actor_loss(dr, store["real"])
                la = lr_ if la is None else la + lr_
            if args.author and store is not None and store.get("dec"):
                lt = real_tree_loss(dr, levels, store["dec"], args)
                la = lt if la is None else la + lt
            if la is not None:
                hopt.zero_grad(set_to_none=True)
                la.backward()
                torch.nn.utils.clip_grad_norm_(dr.head.parameters(), 1.0)
                hopt.step()
        if step % args.log_every == 0 or step == args.updates:
            sec = (time.time() - t0) / step
            log(f"step {step}/{args.updates} ({sec:.3f}s/step, ~{sec * (args.updates - step) / 60:.0f} min left): "
                f"nodes {n_act}, sys steps {counter['sys_steps']}, " + ", ".join(f"{k} {v:.4f}" for k, v in stats.items()))
        if step % args.eval_every == 0 or step == args.updates:
            ev = evaluate(W, S, actor, args, dev, n_act)
            full = evaluate(W, S, actor, args, dev, W.N) if n_act < W.N else ev
            at = analysis_test(W, S, actor, dr, args, dev, n_act, args.arm) if args.arm in ANALYSIS[:4] and not em else None
            curve.append({"step": step, "nodes": n_act, "test": ev, "test_all": full, "analysis": at,
                          "sys_steps": counter["sys_steps"], "seconds": round(time.time() - t0, 1)})
            log(f"step {step} TEST nodes {n_act}: {ev}; all {W.N}: {full}" + (f"; analysis: {at}" if at else ""))
            if first is None and full["success"] >= 0.9:
                first = {"step": step, "sys_steps": counter["sys_steps"], "seconds": round(time.time() - t0, 1)}
            if args.curriculum and ev["success"] >= args.curr_success and n_act < W.N:
                n_act += 1
                log(f"curriculum: {n_act} active nodes")
    final = evaluate(W, S, actor, args, dev, W.N)
    fa = analysis_test(W, S, actor, dr, args, dev, n_act, args.arm) if args.arm in ANALYSIS[:4] and not em else None
    log(f"FINAL all {W.N} nodes: {final}; analysis at {n_act} nodes: {fa}")
    return {"curve": curve, "final": final, "final_analysis": fa, "reached_nodes": n_act, "first_all_nodes_0.9": first,
            "sys_steps": counter["sys_steps"], "params": n_params(actor)}


def learn_plain(args, W, log, dev, gen):
    set_view(args, W)
    net = Plain(W, args).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    log(f"parameters: plain transformer {n_params(net)} (the system: {n_params(NC.Actor(W, args.S, args))})")
    n_act = 1 if args.curriculum else W.N

    def test(n):
        tg = torch.Generator(device=dev).manual_seed(4321)
        task = make_tasks(W, args.test, tg, n, args)
        with torch.no_grad():
            return {"n": n, "success": round(float((net(task).argmax(-1) == task["truth"][:, n - 1]).float().mean()), 4)}

    curve, first, t0 = [], None, time.time()
    for step in range(1, args.updates + 1):
        n = int(torch.randint(1, n_act + 1, (1,), generator=gen, device=dev)) if args.curriculum else W.N
        task = make_tasks(W, args.batch, gen, n, args)
        loss = F.cross_entropy(net(task), task["truth"][:, n - 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.updates:
            sec = (time.time() - t0) / step
            log(f"step {step}/{args.updates} ({sec:.3f}s/step): nodes {n_act}, n {n}, loss {loss.item():.4f}")
        if step % args.eval_every == 0 or step == args.updates:
            ev = test(n_act)
            full = test(W.N) if n_act < W.N else ev
            curve.append({"step": step, "nodes": n_act, "test": ev, "test_all": full, "seconds": round(time.time() - t0, 1)})
            log(f"step {step} TEST nodes {n_act}: {ev}; all {W.N}: {full}")
            if first is None and full["success"] >= 0.9:
                first = {"step": step, "seconds": round(time.time() - t0, 1)}
            if args.curriculum and ev["success"] >= args.curr_success and n_act < W.N:
                n_act += 1
                log(f"curriculum: {n_act} active nodes")
    final = test(W.N)
    log(f"FINAL all {W.N} nodes: {final}")
    return {"curve": curve, "final": final, "final_analysis": None, "reached_nodes": n_act, "first_all_nodes_0.9": first,
            "sys_steps": 0, "params": n_params(net)}


# ============================================================================================ summary / check
def summary(folder: Path):
    groups = {}
    for p in sorted(folder.glob("rd_*.json")):
        groups.setdefault(p.stem.rsplit("_s", 1)[0], []).append(json.loads(p.read_text())["result"])
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        fin = [r["final"]["success"] for r in rs]
        first = [r["first_all_nodes_0.9"]["step"] if r["first_all_nodes_0.9"] else None for r in rs]
        at = [r.get("final_analysis") or {} for r in rs]
        lines.append(f"{key:46s} success {sum(fin) / len(fin):.3f} {fin} nodes {[r['reached_nodes'] for r in rs]} "
                     f"first>=0.9 {first} sys steps (M) {[round(r['sys_steps'] / 1e6, 1) for r in rs]} | analysis: "
                     f"explained {[x.get('explained') for x in at]} fixed {[x.get('fixed') for x in at]} "
                     f"hit step {[x.get('hit_step') for x in at]} hit value {[x.get('hit_value') for x in at]} "
                     f"imagined~real {[x.get('imag_real_corr') for x in at]}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary_rd.txt").write_text(text + "\n")


def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    small = ["--d", "32", "--width", "32", "--dd", "32"]
    a1 = parse(small + ["--topk", "1"])
    W = C.World(7, 3, "chain", 3, 1, dev)
    S, n, R = 3, 3, 8
    actor = NC.Actor(W, S, a1)
    task = NC.make_tasks(W, R, gen, n)
    rows = torch.arange(R)
    with torch.no_grad():
        # top-1 = the old single expert; a root run = dreamer.run; accepting it costs dreamer.run's end error
        st = NC.state(task, *NC.start_cells(W, S, task, a1), 1, n)
        rl, el, wl = DR.sys_act(actor, st)
        lg, wl2, _ = sys_step(actor, st, 1)
        assert torch.allclose(lg, el[rows, rl.argmax(-1)]) and torch.equal(wl, wl2)
        cnt = {"sys_steps": 0}
        rt = roots(W, S, actor, task, n, a1, cnt)
        recs, y, _ = DR.run(W, S, actor, task, n, DR.no_force(R, W.N, dev), a1)
        assert all(torch.equal(rt["view"]["v"][:, t], recs[t]["v"]) and torch.equal(rt["view"]["c"][:, t], recs[t]["c"])
                   for t in range(n))
        rt["cost"], _ = cost_acc(rt, a1)
        assert torch.allclose(rt["cost"], y, atol=1e-5) and cnt["sys_steps"] == R * n
        # a cut = a forced write: the right part = dreamer.run with it forced; the left part costs step t's mismatch
        for kind in (0, 1):
            t = torch.zeros(R, dtype=torch.long)
            cur = rt["view"]["v"][:, 0] if kind == 0 else rt["view"]["c"][:, 0]
            ch = (cur + 1) % (W.P if kind == 0 else S)
            left, right = children(W, S, actor, rt, rows, t, torch.full((R,), kind), ch, n, a1, None)
            f = DR.no_force(R, W.N, dev)
            f["v" if kind == 0 else "c"][:, 0] = ch
            recs2, y2, _ = DR.run(W, S, actor, task, n, f, a1)
            assert all(torch.equal(right["view"]["v"][:, s], recs2[s]["v"]) and torch.equal(right["view"]["c"][:, s], recs2[s]["c"])
                       for s in range(n))
            assert torch.allclose(cost_acc(right, a1)[0], y2, atol=1e-5)
            gv = ch if kind == 0 else rt["view"]["v"][:, 0]
            gc = rt["view"]["c"][:, 0] if kind == 0 else ch
            lv = -torch.log(rt["view"]["p"][rows, 0, gv].clamp(min=FLOOR))
            lc = -torch.log(rt["view"]["q"][rows, 0, gc].clamp(min=FLOOR))
            cl, coll = cost_acc(left, a1)
            assert torch.allclose(cl, lv if kind == 0 else lc, atol=1e-5) and (coll == 0).all()
            cl, coll = cost_acc(left, parse(small + ["--topk", "1", "--aspect", "both"]))
            assert torch.allclose(cl, lv + lc, atol=1e-5) and (coll == 0).all()
        # the author's example: cut B at step 1, then dig the left part by changing A at step 0: if A's cell is not
        # B's, A differs from the left goal (one cell of collateral)
        t1, k0 = torch.ones(R, dtype=torch.long), torch.zeros(R, dtype=torch.long)
        left, _ = children(W, S, actor, rt, rows, t1, k0, (rt["view"]["v"][:, 1] + 1) % W.P, n, a1, None)
        _, lr = children(W, S, actor, left, rows, k0, k0, (left["view"]["v"][:, 0] + 1) % W.P, n, a1, None)
        assert (lr["a"] == 1).all() and (lr["b"] == 1).all() and (lr["gt"] == 1).all()
        flip = (lr["view"]["c"][:, 1] != rt["view"]["c"][:, 1]).float()     # B's writer moved by the new A
        assert torch.equal(cost_acc(lr, a1)[1], (rt["view"]["c"][:, 0] != rt["view"]["c"][:, 1]).float() + flip)
        # the author's measured whole-state mismatch = -log P(step b leaves exactly the wanted cells), by enumeration:
        # P = sum over the cell c step b writes of q(c) p_b(want[c]) prod over other differing cells of p_writer(want)
        aS = parse(small + ["--topk", "1", "--author", "1"])
        for nd in (left, lr):
            got = cost_acc(nd, aS)[0]
            view, b = nd["view"], nd["b"]
            want = wanted(nd)
            for r in range(R):
                bb = int(b[r])
                writer = {}
                for s_ in range(bb):
                    writer[int(view["c"][r, s_])] = s_
                tot = 0.0
                for c in range(S):
                    w_ = int(want[r, c])
                    pr = max(float(view["q"][r, bb, c]), FLOOR) * (max(float(view["p"][r, bb, w_]), FLOOR) if w_ < W.P else FLOOR)
                    for c2 in range(S):
                        w2 = int(want[r, c2])
                        if c2 != c and int(view["cv"][r, bb, c2]) != w2:
                            pr *= max(float(view["p"][r, writer[c2], w2]), FLOOR) if c2 in writer and w2 < W.P else FLOOR
                    tot += pr
                assert abs(float(got[r]) - (-math.log(tot))) < 1e-3, (float(got[r]), -math.log(tot))
    print("check: the author's whole-state mismatch = -log P(the step leaves exactly the wanted cells), by enumeration")
    print("check: top-1 mix = one expert; root run = dreamer.run, its cost = the end error; a cut's right part = the run "
          "with that write forced; left cost = the mismatch of the changed part (or both parts); the author's A/B example "
          "gives one cell of collateral")
    # exhaustive analysis: kept cuts pay, the leaves cover every step of every task exactly once; oracle cuts are right
    a2 = parse(small + ["--depth", "2"])
    actor2 = NC.Actor(W, S, a2)
    with torch.no_grad():
        for mode in ("exhaustive", "oracle", "random"):
            levels = analyse(W, S, actor2, None, task, n, a2, gen, {"sys_steps": 0}, mode)
            leaves = prune(levels, a2, on=mode != "oracle")
            cover = torch.zeros(R, n, dtype=torch.long)
            for d, idx in enumerate(leaves):
                L = levels[d]
                for i in idx.tolist():
                    cover[L["root"][i], int(L["a"][i]):int(L["b"][i]) + 1] += 1
            assert (cover == 1).all(), mode
            for d, L in enumerate(levels[:-1]):
                k = L["keep"]
                if k.any() and mode != "oracle":
                    nx = levels[d + 1]
                    assert (nx["opt"][L["kid_l"][k]] + nx["opt"][L["kid_r"][k]] + a2.cut_cost < L["cost"][k]).all()
                if mode == "oracle" and (L["act"] > 0).any():
                    c = L["act"] > 0
                    t, kind, ch = decode_action(L["act"][c], W.P, S)
                    tr = L["task"]["truth"][c]
                    assert (kind == 0).all() and torch.equal(ch, tr.gather(1, t[:, None]).squeeze(1))
                    assert (L["view"]["v"][c].gather(1, t[:, None]).squeeze(1) != ch).all()
            assert mode == "oracle" or (levels[0]["opt"] <= levels[0]["cost"] + 1e-6).all()
    print("check: exhaustive / random / oracle analyses: kept cuts pay, leaves cover each step once, oracle cuts wrong "
          "steps to their truth")
    # teaching: local loss reaches the system; chain teaching's forward = the recorded run
    loss, _ = teach_loss(W, S, actor2, levels, leaves, n, a2, R, {"sys_steps": 0})
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor2.parameters())
    z = torch.zeros(R, dtype=torch.long)
    lgs, _ = run_soft(W, S, actor2, task, *NC.start_cells(W, S, task, a2), z, z + n - 1, n, a2)
    with torch.no_grad():
        r2 = roots(W, S, actor2, task, n, a2, None)
    assert torch.equal(lgs.argmax(-1), r2["view"]["v"][:, n - 1])
    assert torch.allclose(lgs.softmax(-1), r2["view"]["p"][:, n - 1], atol=1e-5)
    # the Dreamer's pieces
    dr = Dreamer(W, S, a2)
    with torch.no_grad():
        H, Hp, M = dr.wm.filter(task, r2["view"], n)
        assert H.shape == (R, n, 32) and Hp.shape == (R, n, 32)
        assert torch.equal(dr.wm.rollout(H, M, z + 1, z, z, z + 1), H)       # t = b: nothing to roll
        lg, V = dr.policy(dict(r2, depth=0), H)
        assert lg.shape == (R, 1 + n * (W.P + S)) and V.shape == (R,)
    lw, _ = wm_loss(dr, {"task": task, "view": r2["view"], "n": n}, None)
    li, _ = imagine(dr, {"task": task, "view": r2["view"], "n": n}, a2)
    assert torch.isfinite(lw) and torch.isfinite(li)
    print("check: teaching reaches the system; chain teaching replays the run; world model and imagination run")
    # the fix: with the system as the proposal a run's weight is p(answer | run); a zero Dreamer proposal is the system
    # itself; weights sum to 1 per task; what the system sees under --view stream / --hide_ops; fixed-op tasks
    a3 = parse(small + ["--K_em", "4"])
    actor3 = NC.Actor(W, S, a3)
    dr3 = Dreamer(W, S, a3)
    cnt = {"sys_steps": 0}
    with torch.no_grad():
        g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
        r1 = em_runs(W, S, actor3, None, task, n, a3, g1, cnt)
        r2 = em_runs(W, S, actor3, dr3, task, n, a3, g2, cnt)
        ar4 = torch.arange(R * 4)
        lpy = torch.log(r1["view"]["p"][ar4, n - 1, r1["task"]["truth"][:, n - 1]])
        assert torch.allclose(r1["logw"], lpy, atol=1e-5)
        assert torch.allclose(r2["logw"], r1["logw"], atol=1e-5) and torch.equal(r2["view"]["v"], r1["view"]["v"])
        assert torch.allclose(r1["w"].view(R, 4).sum(1), torch.ones(R), atol=1e-5)
        assert (r1["view"]["v"][:, n - 1] == r1["task"]["truth"][:, n - 1]).all()
        set_view(parse(small + ["--view", "stream", "--hide_ops", "0"]))
        st = NC.state(task, *NC.start_cells(W, S, task, a3), 1, n)
        vs = view_state(st, W.O, W.P)
        assert (vs["x"][:, 2] == task["x"][:, 2]).all() and (vs["x"][:, [0, 1, 3]] == W.P).all()
        assert (vs["op"][:, 1] == task["op"][:, 1]).all() and (vs["op"][:, [0, 2]] == W.O).all()
        set_view(parse(small))
        Wf = C.World(7, 5, "chain", 4, 1, dev)
        tf = make_tasks(Wf, 6, gen, 4, parse(small + ["--ops_mode", "fixed"]))
        assert (tf["op"] == torch.tensor([0, 1, 2, 3])[None]).all()
        # anti-collapse: with the system as proposal the weights without the answer are uniform (v = 1 / K), so the
        # middle steps learn w - v, which sums to 0 per task; with a uniform share the weights still sum to 1
        assert torch.allclose(r1["v"], torch.full_like(r1["v"], 0.25), atol=1e-5)
        assert torch.allclose((r1["w"] - r1["v"]).view(R, 4).sum(1), torch.zeros(R), atol=1e-5)
        ae = parse(small + ["--K_em", "4", "--eps_em", "0.2"])
        r3 = em_runs(W, S, actor3, dr3, task, n, ae, torch.Generator().manual_seed(6), cnt)
        assert torch.allclose(r3["w"].view(R, 4).sum(1), torch.ones(R), atol=1e-5)
        assert torch.allclose(r3["v"].view(R, 4).sum(1), torch.ones(R), atol=1e-5)
        # uniform cell prior: the same draws (same proposal), each middle cell's factor p(c) replaced by 1 / S
        au = parse(small + ["--K_em", "4", "--cell_prior", "uniform"])
        r5 = em_runs(W, S, actor3, None, task, n, au, torch.Generator().manual_seed(5), cnt)
        assert torch.equal(r5["view"]["v"], r1["view"]["v"]) and torch.equal(r5["view"]["c"], r1["view"]["c"])
        pc = r1["view"]["q"][ar4[:, None], torch.arange(n - 1)[None], r1["view"]["c"][:, :n - 1]]
        assert torch.allclose(r5["logw"], r1["logw"] - (n - 1) * math.log(S) - torch.log(pc).sum(1), atol=1e-4)
        assert torch.allclose(r5["w"].view(R, 4).sum(1), torch.ones(R), atol=1e-5)
        # Latin-square tasks: every table a Latin square; the truth follows the tables; the last input alone tells
        # nothing (best guess from it ~ 1 / P)
        Wl = C.World(7, 4, "chain", 4, 1, dev)
        al = parse(small + ["--ops_mode", "latin"])
        L = latin_tables(Wl)
        srt = torch.arange(7)
        assert all(torch.equal(L[t].sort(0).values, srt[:, None].expand(7, 7)) and
                   torch.equal(L[t].sort(1).values, srt[None].expand(7, 7)) for t in range(4))
        tl = make_tasks(Wl, 50000, torch.Generator().manual_seed(2), 4, al)
        z = tl["x"][:, 0]
        for t in range(4):
            z = L[t][z, tl["x"][:, t + 1]]
            assert torch.equal(z, tl["truth"][:, t])
        cntl = torch.zeros(7, 7)
        cntl.index_put_((tl["x"][:, 4], tl["truth"][:, 3]), torch.ones(50000), accumulate=True)
        assert float(cntl.max(1).values.sum() / 50000) < 0.16
    lv5, lc5 = run_logp(W, S, actor3, r1, n, a3, parts=True)
    assert torch.allclose(lv5 + lc5, run_logp(W, S, actor3, r1, n, a3)) and (lc5[:, n - 1] == 0).all()
    print("check: uniform cell prior: same draws, cell factors 1 / S instead of the writer's p; parts of log p add up")
    # dgrad with an exact copy = gradient descent (same gradient on the system's weights), with and without the writer
    import copy as copymod
    for sw in (0, 1):
        ag = parse(small + ["--soft_writer", str(sw)])
        actg = NC.Actor(W, S, ag)
        cp = copymod.deepcopy(actg)
        l1, _ = st_chain(W, S, actg, task, n, ag)
        g1 = torch.autograd.grad(l1, list(actg.parameters()), allow_unused=True)
        l2, _ = st_chain(W, S, actg, task, n, ag, cp)
        g2 = torch.autograd.grad(l2, list(actg.parameters()), allow_unused=True)
        for a_, b_ in zip(g1, g2):
            assert (a_ is None) == (b_ is None) and (a_ is None or torch.allclose(a_, b_, atol=1e-5, rtol=1e-3)), sw
        assert all(q.grad is None for q in cp.parameters())
    print("check: the copy's gradient with an exact copy equals gradient descent (writer soft and hard); the copy "
          "itself gets no gradient from it")
    # Shapley over the writers' proposals: the values add up to the worth of all proposals applied together
    ash = parse(small + ["--soft_writer", "1", "--shapley", "5"])
    actsh = NC.Actor(W, S, ash)
    with torch.no_grad():
        Bt, o_ = task["x"].shape[0], NC.off(ash)
        arb = torch.arange(Bt)
        v0, s0 = NC.start_cells(W, S, task, ash)
        vs_, cs_, lps_, lqs_ = [], [], [], []
        for r in range(n):
            lg, wl, _ = sys_step(actsh, NC.state(task, v0, s0, r, n), ash.topk)
            lps_.append(F.log_softmax(lg, -1)); lqs_.append(F.log_softmax(wl, -1))
            vs_.append(lg.argmax(-1)); cs_.append(wl.argmax(-1))
            v0, s0 = v0.clone(), s0.clone()
            v0[arb, cs_[-1]], s0[arb, cs_[-1]] = vs_[-1], r + o_
        gq = torch.Generator().manual_seed(3)
        wv_ = [torch.randn(Bt, W.P, generator=gq) for _ in range(n)]
        wc_ = [torch.randn(Bt, S, generator=gq) for _ in range(n)]
        cand, phi = shapley_writers(W, S, actsh, task, n, ash, vs_, cs_, wv_, wc_, lps_, lqs_)
        v1, s1 = NC.start_cells(W, S, task, ash)
        grand = torch.zeros(Bt)
        for r in range(n):
            lg, wl, _ = sys_step(actsh, NC.state(task, v1, s1, r, n), ash.topk)
            grand += (wv_[r] * (F.log_softmax(lg, -1) - lps_[r])).sum(-1) + (wc_[r] * (F.log_softmax(wl, -1) - lqs_[r])).sum(-1)
            if r < n - 1:
                v1, s1 = v1.clone(), s1.clone()
                v1[arb, cand[:, r]], s1[arb, cand[:, r]] = vs_[r], r + o_
        assert torch.allclose(phi.sum(1), grand, atol=1e-4), (phi.sum(1)[:4], grand[:4])
        assert (cand != torch.stack(cs_[:n - 1], 1)).all()
    print("check: the writers' Shapley values add up to the worth of all their proposals together; a proposal is "
          "never the cell already chosen")
    print("check: centred weights sum to 0 per task (system proposal: v = 1 / K); a uniform share keeps weights "
          "normalised; Latin-square tasks: Latin tables, truth follows them, the last input alone guesses ~1 / 7")
    print("check: weighted runs: system proposal -> weight = p(answer | run); a zero Dreamer proposal = the system; "
          "weights sum to 1; stream view and fixed-op tasks as specified")
    log = Log(None)
    base = ["--updates", "3", "--batch", "16", "--test", "32", "--test_tasks", "32", "--eval_every", "2", "--log_every", "1",
            "--prefill", "1", "--nodes", "3", "--S", "3", "--d", "32", "--width", "32", "--dd", "32", "--curr_success", "0.0",
            "--wm_cuts", "64", "--imag_batch", "16"]
    for extra in (["--arm", "dreamer"], ["--arm", "random"], ["--arm", "exhaustive", "--depth", "2"], ["--arm", "oracle"],
                  ["--arm", "root"], ["--arm", "backprop"], ["--arm", "plain"], ["--arm", "dreamer", "--teach", "chain"],
                  ["--arm", "dreamer", "--dig", "left"], ["--arm", "dreamer", "--dig", "right"],
                  ["--arm", "dreamer", "--actor_real", "1", "--imagine", "0"], ["--arm", "dreamer", "--wm_obs", "old"],
                  ["--arm", "dreamer", "--group", "32", "--rounds", "2"], ["--arm", "dreamer", "--program", "tree"],
                  ["--arm", "dreamer", "--start", "acc", "--topk", "3"], ["--arm", "dreamer", "--prune", "0", "--M", "1"],
                  ["--arm", "dreamer", "--aspect", "both", "--curriculum", "0"], ["--arm", "dreamer", "--author", "1"],
                  ["--arm", "em", "--K_em", "4", "--dep", "1"], ["--arm", "reinforce", "--K_em", "4"],
                  ["--arm", "dreamer", "--em", "1", "--K_em", "4", "--curriculum", "0"],
                  ["--arm", "dreamer", "--em", "1", "--K_em", "4", "--qlearn", "wake"],
                  ["--arm", "em", "--K_em", "4", "--view", "stream", "--hide_ops", "1", "--ops_mode", "fixed", "--ops", "3"],
                  ["--arm", "plain", "--hide_ops", "1", "--ops_mode", "fixed"],
                  ["--arm", "backprop", "--view", "stream", "--dep", "1"],
                  ["--arm", "em", "--K_em", "4", "--center", "1", "--eps_em", "0.1", "--ops_mode", "latin",
                   "--hide_ops", "1", "--view", "stream", "--dep", "1"],
                  ["--arm", "dreamer", "--em", "1", "--K_em", "4", "--center", "1", "--eps_em", "0.1",
                   "--ops_mode", "latin", "--hide_ops", "1", "--view", "stream"],
                  ["--arm", "reinforce", "--K_em", "4", "--rl_ent", "0.01", "--ops_mode", "latin"],
                  ["--arm", "oracle", "--ops_mode", "latin", "--hide_ops", "1", "--view", "stream"],
                  ["--arm", "plain", "--ops_mode", "latin", "--hide_ops", "1"],
                  ["--arm", "backprop", "--writer_rl", "1", "--rl_ent", "0.01", "--program", "tree", "--S", "2",
                   "--view", "own"],
                  ["--arm", "dgrad", "--copy_steps", "2", "--program", "tree", "--S", "2", "--view", "own",
                   "--soft_writer", "1", "--dep", "1"],
                  ["--arm", "backprop", "--soft_writer", "1", "--program", "tree", "--S", "2", "--view", "own"],
                  ["--arm", "want", "--program", "tree", "--S", "2", "--view", "own", "--curriculum", "0"],
                  ["--arm", "want", "--soft_writer", "1", "--program", "tree", "--S", "2", "--view", "own",
                   "--curriculum", "0", "--dep", "1"],
                  ["--arm", "want", "--soft_writer", "1", "--shapley", "3", "--program", "tree", "--S", "2",
                   "--view", "own", "--curriculum", "0"],
                  ["--arm", "em", "--K_em", "4", "--center", "1", "--eps_em", "0.1", "--cell_prior", "uniform",
                   "--program", "tree", "--S", "2", "--view", "own", "--dep", "1"],
                  ["--arm", "dreamer", "--em", "1", "--K_em", "4", "--center", "1", "--eps_em", "0.1",
                   "--cell_prior", "uniform", "--program", "tree", "--S", "2", "--view", "own"]):
        aa = parse(base + extra)
        Wx = C.World(aa.P, aa.ops, aa.program, aa.nodes, 1, dev)
        learn(aa, Wx, log, dev, torch.Generator().manual_seed(1))
        print(f"check: {' '.join(extra)} ran")
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/exp12_recursive_dreamer/by_hand",
                   help="folder for NAME.log and NAME.json; '-': no files, the log to stdout and the result as one "
                        "'@@RESULT {json}' line (the GPU gate)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--P", type=int, default=7)
    p.add_argument("--ops", type=int, default=3)
    p.add_argument("--program", choices=["chain", "tree"], default="chain")
    p.add_argument("--nodes", type=int, default=3)
    p.add_argument("--S", type=int, default=3)
    p.add_argument("--start", choices=["x", "acc"], default="x")
    # the system (as nocheat.py) with top-k experts
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--topk", type=int, default=2, help="experts mixed per step (the author: at least 2)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--arm", choices=["dreamer", "random", "exhaustive", "oracle", "root", "backprop", "plain", "em",
                                     "reinforce", "dgrad", "want"],
                   default="dreamer")
    # the analysis
    p.add_argument("--depth", type=int, default=3, help="levels of cuts")
    p.add_argument("--M", type=int, default=4, help="proposed cuts per segment, each recomputed for real")
    p.add_argument("--lam", type=float, default=1.0, help="price of a state mismatch against the end error")
    p.add_argument("--collateral", type=float, default=-math.log(FLOOR), help="cost of another cell that differs")
    p.add_argument("--cut_cost", type=float, default=0.01, help="price of one cut (one recomputation)")
    p.add_argument("--prune", type=int, default=1, help="a cut stays only if its parts cost less than accepting")
    p.add_argument("--teach", choices=["local", "chain"], default="local")
    p.add_argument("--diff", choices=["parts", "state"], default="parts",
                   help="state goal mismatch: parts (mine: changed part + H per other differing cell) or state (the "
                        "author's whole-state mismatch measured from the system's distributions, no constants)")
    p.add_argument("--aspect", choices=["changed", "both"], default="changed",
                   help="an accepted state goal teaches the changed part only (the author's expert or writer) or both")
    p.add_argument("--dig", choices=["both", "left", "right"], default="both")
    p.add_argument("--lookahead", type=int, default=1, help="the critic's estimate of digging the parts in the choice")
    p.add_argument("--chunk", type=int, default=8192)
    # the Dreamer
    p.add_argument("--dd", type=int, default=128)
    p.add_argument("--dl", type=int, default=2, help="task encoder layers of the world model")
    p.add_argument("--hl", type=int, default=2, help="actor-critic layers")
    p.add_argument("--d_lr", type=float, default=3e-4)
    p.add_argument("--wm_steps", type=int, default=2)
    p.add_argument("--wm_obs", choices=["full", "old"], default="full")
    p.add_argument("--buffer", type=int, default=32, help="recent batches kept for the world model and imagination")
    p.add_argument("--wm_cuts", type=int, default=512, help="real cuts kept per batch for the world model")
    p.add_argument("--imag_batch", type=int, default=128)
    p.add_argument("--imagine", type=int, default=1, help="actor and critic learn in imagination")
    p.add_argument("--actor_real", type=int, default=0, help="the actor also learns from the real gains")
    p.add_argument("--em", type=int, default=0,
                   help="the fix (with --arm dreamer): K runs per task drawn from the Dreamer's proposal mixed with the "
                        "system's own distribution, weighted by p(run, answer) / q(run); every step learns its choice")
    p.add_argument("--K_em", type=int, default=8, help="runs per task (--arm em / reinforce / dreamer --em 1)")
    p.add_argument("--eps_em", type=float, default=0.0, help="share of uniform choices in the proposal of the runs")
    p.add_argument("--center", type=int, default=0, help="the middle steps learn with w - v (see em_loss)")
    p.add_argument("--cell_prior", choices=["system", "uniform"], default="system",
                   help="prior of the cell choices in the weights of the runs: the system's own writer, or uniform "
                        "(the cells then learn with w; see em_loss)")
    p.add_argument("--rl_ent", type=float, default=0.0, help="entropy bonus of REINFORCE")
    p.add_argument("--soft_writer", type=int, default=0,
                   help="--arm backprop / dgrad: straight-through cell choice, so the error also reaches the writer")
    p.add_argument("--copy_steps", type=int, default=5, help="--arm dgrad: the copy's updates per system update")
    p.add_argument("--shapley", type=int, default=0,
                   help="--arm want --soft_writer 1: random orders per task for the writers' Shapley values (0: off)")
    p.add_argument("--copy_probe", type=int, default=1,
                   help="--arm dgrad: the copy also learns the system's answers on states with one cell changed")
    p.add_argument("--writer_rl", type=int, default=0,
                   help="--arm backprop: the writer learns by REINFORCE (reward log p(right answer)), the rest by gradient")
    p.add_argument("--qlearn", choices=["wake", "sleep", "both"], default="both",
                   help="how the Dreamer's proposal learns: from the weighted runs, from dreams (free runs), or both")
    p.add_argument("--view", choices=["all", "stream", "own"], default="all",
                   help="what a step sees: everything; (stream) only the cells, its own op and the next input; (own) "
                        "only the cells, its own op and the inputs its own node reads (trees too)")
    p.add_argument("--hide_ops", type=int, default=0, help="the system sees no ops")
    p.add_argument("--ops_mode", choices=["random", "fixed", "latin"], default="random",
                   help="fixed: position t always uses table t mod O (a chain of different functions); latin: a random "
                        "Latin square per position (chains)")
    p.add_argument("--dep", type=int, default=0, help="test: does the answer depend on each step (interventions)")
    p.add_argument("--author", type=int, default=0,
                   help="the author's variant: the Dreamer decides alone (one action drawn from its policy, accept "
                        "included; eps and prefill as agreed); no check of the choice, no pruning, no M proposals; "
                        "measured costs only (--diff state, cut_cost 0), any depth; it learns from the real results of "
                        "its decisions and in imagination")
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--prefill", type=int, default=300, help="first updates with random proposals")
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--plain_layers", type=int, default=3)
    # schedule
    p.add_argument("--curriculum", type=int, default=1)
    p.add_argument("--curr_success", type=float, default=0.8)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--group", type=int, default=0, help="pool of tasks gone through --rounds times (0: fresh batches)")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--test", type=int, default=1024)
    p.add_argument("--test_tasks", type=int, default=512)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=50)
    # nocheat.Actor's settings that stay at the system's defaults
    p.add_argument("--act_rem", type=int, default=0)
    p.add_argument("--act_flags", type=int, default=0)
    p.add_argument("--act_ops", default="read")
    p.add_argument("--n_ens", type=int, default=1)
    p.add_argument("--v_clock", type=int, default=0)
    p.add_argument("--v_private", type=int, default=0)
    p.add_argument("--v_share_grad", type=float, default=0.0)
    p.add_argument("--eps_r", type=float, default=0.0)
    p.add_argument("--eps_v", type=float, default=0.0)
    p.add_argument("--eps_w", type=float, default=0.0)
    a = p.parse_args(argv)
    if a.author:      # the author's variant: measured costs only, any depth, learning from the real results
        a.diff, a.cut_cost, a.depth, a.prune = "state", 0.0, 64, 0
    return a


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
    if not args.name:
        args.name = f"rd_{args.program}{args.nodes}_{args.arm}_s{args.seed}"
    if args.group and args.group % args.batch:
        raise SystemExit("--group must be a multiple of --batch")
    if args.start == "acc" and args.program != "chain":
        raise SystemExit("--start acc is for chains")
    if args.ops_mode == "latin" and args.program != "chain":
        raise SystemExit("--ops_mode latin is for chains")
    if args.out == "-":                  # the GPU gate: no files; the log is stdout, the result one line of it
        log = Log(None)
    else:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    W = C.World(args.P, args.ops, args.program, args.nodes, 1, dev)
    res = learn(args, W, log, dev, gen)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": res}
    if args.out == "-":
        print("@@RESULT " + json.dumps(rec), flush=True)
    else:
        tmp = out / f"{args.name}.json.tmp"
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
