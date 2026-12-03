"""Registers without hints (2026-12-01, cells part 5): no program graph, no cell tags (node ids), no oracle writer,
no argument lookup. Hypotheses and criteria: NOTES_cells5.md.

Task: a chain or tree program over N + 1 inputs (values mod P, ops from O tables; cells.World gives the truth). It is
shown as tokens at fixed positions (the layout of a program type is fixed, like a task format): input values
x_0..x_N and node ops op_0..op_N-1 (inactive beyond the curriculum's n_act). S work cells hold a value or nothing
and the step at which they were written (the system's own clock; nothing says which node a cell holds).
Step t: a small transformer encodes the state; a router picks one of E experts (MLPs on the clock token); the
expert gives a value; a writer (pointer over work cells) picks the cell. After n_act steps the answer is the value
written at the last step. Nothing tells the system which node to compute, where its arguments are or where to write.
Learning without a differentiable path (as cells2): experts, router and writer by cross-entropy towards softmax of
candidate scores, score = V of the next state (vmax); V only from the episodes' success. A row whose candidates
score within tau_floor of the best V of each other gives (almost) no update (--flat weight; before: it pulled the
learner to uniform and erased learned steps). Curriculum on n_act with mixed lengths: a share --mix of the updates
uses fewer steps, so earlier steps and V's checks of short tasks stay trained. The critic goes first (--gate 1):
after a node is added, the system learns from episodes of the new length only once V predicts their outcome
(running AUC of V at their end >= --gate_auc, or after --gate_max updates); until then those episodes train V only,
and with --gate_freeze 1 the system does not learn at all meanwhile (else it keeps learning on the shorter ones).
V = P(success | cells, inputs): V does not see the clock (--v_clock 0, the author's 'V sees only the cells and
the input'), so the middle of a long task looks to V like the end of a short one and V's end check carries over;
the write steps of the cells stay visible. The whole program is shown; which ops are asked (and so where the answer
is) only V sees. The system sees its step t, not how many are left (--act_rem 0) nor which ops are asked
(--act_flags 0), and at step t the program read so far: ops 0..t (--act_ops read; with every op visible the unread
ones were noise and one node was no longer learned on CPU): at step t it computes node t whatever the length, so
adding a node to the curriculum leaves the input of the learned steps unchanged (the first cells5 run and CPU checks: it changed, and the learned first step
gave garbage at once on two nodes, without any training on them).
  --V sep    its own transformer
  --V same   the system's own trunk with a question token, its own blocks on top (--v_private 2) and head (the
             same model, another input and output); V's gradient into the shared trunk is scaled by --v_share_grad
             (default 0: V reads the system's features; at 1 and at 0.1 V's training on a new length wore away the
             features of the learned steps)
V training (--vtrain, parts joined by '-'):
  mc    every state of an episode -> the episode's success, and Bellman V(s_t) -> V(s_t+1) (--bellman)
  br    branching: from one random step of a fraction of the episodes, k continuations of the current system with
        the environment's check; the share of successes labels that state (costs steps and checks)
  lam   imagination (Dreamer-style): the same continuations without the check; label = lambda-return of V along
        them (costs steps, no checks)
  ens   n_ens V heads on bootstrap halves of the episodes; candidates scored by mean - kappa * std (pessimism)
Credit of the parts of one step (--credit): a step chooses its value (via the routed expert) and its cell together,
and the step is good only if both are; each part is scored on the grid V(s'(value, cell)):
  cf    the other part as played (vmax with it fixed; parts 2-4). With a weak expert it teaches the writer to hide
        its errors: over the argument a wrong value cannot be checked and V gives the base rate, more than the 0 of a
        checked wrong value (seen in the first cells5 run)
  marg  the other part drawn from the system's own policy (imagined by the system itself; default): hiding gains
        nothing on average
  shap  Shapley value of the part in the two-part game = (cf + marg) / 2 (absent part drawn from the policy)
  The router is scored by its experts' greedy values on the value part's scores.
Environment checks (--check_frac f): only a share f of the episodes get their success checked; the others are
dropped from V's training (--unlabeled drop) or used as imagined episodes: Bellman consistency along them up to V's
own judgement of their end (--unlabeled imagine; Dreamer's economy: few real outcomes, the rest in imagination).
--start acc (chains): the first input already sits in work cell 0, so every step is 'the last result and the next
input' (the task's natural form as a running computation; no structure given). --train_steps last: experts and
router learn a step only where it is the last of its episode (V judges it at the end, its most reliable view);
the writer learns on every step; with --lengths uniform every step is the last of some episodes.
--arm rl: REINFORCE with a group baseline instead (no V).
Metrics: success at n_act and on all N nodes (greedy); V's error and bias at each step against k = 16 real
continuations; writes over a filled cell and over the cell written at the step before; expert calls and checks.
  python nocheat.py --check          CPU, seconds: every mode runs, shapes, candidate states
  python nocheat.py --summary DIR     tables (nc_* jobs)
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
from runlog import Log, code_version


# ============================================================================================ model
class Block(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.H, d // self.H).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.H)
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.o(y)
        return x + self.mlp(self.ln2(x))


class Trunk(nn.Module):
    """State -> token hiddens. Tokens: [clock, (question), x_0..x_n_in-1, op_0..op_N-1, work_0..work_S-1]."""

    def __init__(self, W, S, d, H, L):
        super().__init__()
        P, O, N = W.P, W.O, W.N
        self.val = nn.Embedding(P + 1, d)                      # values; EMPTY = P
        self.opv = nn.Embedding(O + 1, d)                      # ops
        self.actv = nn.Embedding(2, d)                         # op asked in this task or not
        self.stamp = nn.Embedding(N + 2, d)                    # stamp of a work cell; never = N + 1
        self.pos = nn.Embedding(max(W.n_in, N, S), d)
        self.typ = nn.Embedding(5, d)                          # clock, question, x, op, work
        self.clk = nn.Embedding(N + 2, d)                      # step t; N + 1 = hidden (V's view)
        self.rem = nn.Embedding(N + 2, d)
        self.none = N + 1
        self.act_rem = 0
        self.act_flags = 0
        self.act_ops = "read"
        self.n_ops = O                                         # index of an op not read yet
        self.blocks = nn.ModuleList([Block(d, H) for _ in range(L)])
        self.ln = nn.LayerNorm(d)

    def forward(self, st, question=False, vview=False):
        x, op, val, stamp = st["x"], st["op"], st["val"], st["stamp"]
        R = x.shape[0]
        T, pos = self.typ.weight, self.pos.weight
        t, rem = st["t"], st["rem"]
        if vview:                                              # V sees the cells and the input, not the clock
            t, rem = torch.full_like(t, self.none), torch.full_like(rem, self.none)
        elif not self.act_rem:                                 # the system knows its step, not how many are left
            rem = torch.full_like(rem, self.none)
        toks = [(self.clk(t) + self.rem(rem) + T[0])[:, None]]
        if question:
            toks.append(T[1][None, None].expand(R, 1, -1))
        toks.append(self.val(x) + pos[:x.shape[1]] + T[2])
        if not vview and self.act_ops == "read":             # the system has read the program up to step t
            later = torch.arange(op.shape[1], device=op.device)[None] > st["t"][:, None]
            op = torch.where(later, torch.full_like(op, self.n_ops), op)
        opt = self.opv(op) + pos[:op.shape[1]] + T[3]
        if vview or self.act_flags:                            # only V needs to know which nodes are asked
            opt = opt + self.actv(st["act"])
        toks.append(opt)
        toks.append(self.val(val) + self.stamp(stamp) + pos[:val.shape[1]] + T[4])
        h = torch.cat(toks, 1)
        for b in self.blocks:
            h = b(h)
        return self.ln(h)


class Actor(nn.Module):
    """Router, E experts (2-layer MLPs on the clock token), writer (pointer over work cells); vhead for --V same."""

    def __init__(self, W, S, args):
        super().__init__()
        d, E, w = args.d, args.experts, args.width
        self.S, self.E = S, E
        self.trunk = Trunk(W, S, d, args.heads, args.layers)
        self.trunk.act_rem = args.act_rem
        self.trunk.act_flags = args.act_flags
        self.trunk.act_ops = args.act_ops
        self.router = nn.Linear(d, E)
        self.w1 = nn.Parameter(torch.randn(E, d, w) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(E, w))
        self.w2 = nn.Parameter(torch.randn(E, w, w) / math.sqrt(w))
        self.b2 = nn.Parameter(torch.zeros(E, w))
        self.w3 = nn.Parameter(torch.randn(E, w, W.P) / math.sqrt(w))
        self.b3 = nn.Parameter(torch.zeros(E, W.P))
        self.wq, self.wk = nn.Linear(d, d), nn.Linear(d, d)
        self.vhead = nn.Linear(d, args.n_ens)
        self.v_clock = args.v_clock
        self.vblocks = nn.ModuleList([Block(d, args.heads) for _ in range(args.v_private)])
        self.v_share_grad = args.v_share_grad

    def act(self, st):
        h = self.trunk(st)
        h0, hw = h[:, 0], h[:, -self.S:]
        z = F.gelu(torch.einsum("rd,edw->rew", h0, self.w1) + self.b1)
        z = F.gelu(torch.einsum("rew,ewv->rev", z, self.w2) + self.b2)
        el = torch.einsum("rew,ewp->rep", z, self.w3) + self.b3                  # (R, E, P)
        wl = (self.wq(h0)[:, None] * self.wk(hw)).sum(-1) / math.sqrt(h0.shape[-1])   # (R, S)
        return self.router(h0), el, wl

    def v_logits(self, st):
        h = self.trunk(st, question=True, vview=not self.v_clock)
        g = self.v_share_grad
        if g < 1:                                              # V's gradient into the shared trunk scaled by g
            h = h.detach() + g * (h - h.detach())
        for b in self.vblocks:                                 # V's own blocks on top of the shared trunk
            h = b(h)
        return self.vhead(h[:, 1])                             # (R, n_ens)


class VNet(nn.Module):
    def __init__(self, W, S, args):
        super().__init__()
        self.trunk = Trunk(W, S, args.d, args.heads, args.layers)
        self.head = nn.Linear(args.d, args.n_ens)
        self.v_clock = args.v_clock

    def v_logits(self, st):
        return self.head(self.trunk(st, vview=not self.v_clock)[:, 0])


# ============================================================================================ world, rollouts
def make_tasks(W, B, gen, n_act):
    """The whole program is shown (all N ops) with a flag per op: asked (node < n_act) or not; the answer is node
    n_act - 1 (its truth does not depend on later nodes). Before: inactive ops were a separate token, so adding a node
    changed the input of every earlier step."""
    t = W.tasks(B, gen, W.N)
    act = (torch.arange(W.N, device=t["op"].device)[None] < n_act).long().expand(B, -1)
    return {"x": t["val"][:, :W.n_in], "op": t["op"], "act": act, "truth": t["truth"]}


def state(task, val, stamp, t, n_act):
    R = val.shape[0]
    tt = t if torch.is_tensor(t) else torch.full((R,), t, dtype=torch.long, device=val.device)
    return {"x": task["x"], "op": task["op"], "act": task["act"], "val": val, "stamp": stamp, "t": tt,
            "rem": n_act - tt}


def rep(task, k):
    return {key: v.repeat_interleave(k, 0) for key, v in task.items()}


def sub(task, idx):
    return {key: v[idx] for key, v in task.items()}


def empty_cells(W, S, R, dev):
    return (torch.full((R, S), W.P, dtype=torch.long, device=dev),
            torch.full((R, S), W.N + 1, dtype=torch.long, device=dev))


def start_cells(W, S, task, args):
    """Work cells at the start: empty, or with --start acc (chains) the first input already in cell 0 (stamp 0),
    so every step is the same operation: the last result and the next input (an accumulator)."""
    val, stamp = empty_cells(W, S, task["x"].shape[0], task["x"].device)
    if args.start == "acc":
        val[:, 0] = task["x"][:, 0]
        stamp[:, 0] = 0
    return val, stamp


def off(args):
    """Stamp of the value written at step t is t + off(args)."""
    return 1 if args.start == "acc" else 0


def rollout(W, S, actor, task, n_act, args, gen, greedy=False, start=None):
    """From start (val, stamp, t0) or empty cells; returns per-step records (state before the step), success, the
    final cells."""
    R = task["x"].shape[0]
    dev = task["x"].device
    val, stamp, t0 = start if start is not None else (*start_cells(W, S, task, args), 0)
    o = off(args)
    ar = torch.arange(R, device=dev)
    recs, last = [], None
    for t in range(t0, n_act):
        st = state(task, val, stamp, t, n_act)
        rl, el, wl = actor.act(st)
        e = C.sample(rl, args.eps_r, gen, greedy)
        v = C.sample(el[ar, e], args.eps_v, gen, greedy)
        c = C.sample(wl, args.eps_w, gen, greedy)
        recs.append({"val": val, "stamp": stamp, "t": t, "e": e, "v": v, "c": c, "el": el, "wl": wl,
                     "over": val[ar, c] != W.P, "over_prev": stamp[ar, c] == t - 1 + o})
        val, stamp = val.clone(), stamp.clone()
        val[ar, c] = v
        stamp[ar, c] = t + o
        last = v
    success = last == task["truth"][:, n_act - 1]
    return recs, success, val, stamp


class Value:
    """V(state) -> probabilities (R, n_ens), chunked; score = mean - kappa * std over heads."""

    def __init__(self, net, args):
        self.net, self.args = net, args

    def logits(self, st):
        return self.net.v_logits(st)

    def probs(self, st, chunk=8192):
        R = st["x"].shape[0]
        out = [torch.sigmoid(self.logits({k: v[i:i + chunk] for k, v in st.items()})) for i in range(0, R, chunk)]
        return torch.cat(out)

    def score(self, st):
        p = self.probs(st)
        if p.shape[1] == 1:
            return p[:, 0]
        return p.mean(1) - self.args.kappa * p.std(1, unbiased=False)


def candidate_states(W, S, task, rec, n_act, o=0):
    """Expert candidates: each value into the chosen cell (R, P); writer candidates: the chosen value into each
    cell (R, S); all as states after step t."""
    R = task["x"].shape[0]
    dev = task["x"].device
    P, t = W.P, rec["t"]
    ar = torch.arange(R, device=dev)
    ve = rec["val"][:, None].repeat(1, P, 1)
    se = rec["stamp"][:, None].repeat(1, P, 1)
    pa = torch.arange(P, device=dev)
    ve[ar[:, None], pa[None], rec["c"][:, None]] = pa[None]
    se[ar[:, None], pa[None], rec["c"][:, None]] = t + o
    vw = rec["val"][:, None].repeat(1, S, 1)
    sw = rec["stamp"][:, None].repeat(1, S, 1)
    js = torch.arange(S, device=dev)
    vw[ar[:, None], js[None], js[None]] = rec["v"][:, None]
    sw[ar[:, None], js[None], js[None]] = t + o
    task2 = {k: torch.cat([v.repeat_interleave(P, 0), v.repeat_interleave(S, 0)]) for k, v in task.items()}
    val = torch.cat([ve.view(R * P, S), vw.view(R * S, S)])
    stamp = torch.cat([se.view(R * P, S), sw.view(R * S, S)])
    return state(task2, val, stamp, t + 1, n_act)


def grid_states(W, S, task, rec, n_act, o=0):
    """Every (value, cell) pair of step t written into the state before it: (R * P * S) states after step t, in the
    order row, value, cell."""
    R = task["x"].shape[0]
    dev = task["x"].device
    P, t = W.P, rec["t"]
    pa, js = torch.arange(P, device=dev), torch.arange(S, device=dev)
    val = rec["val"][:, None, None, :].repeat(1, P, S, 1)
    stamp = rec["stamp"][:, None, None, :].repeat(1, P, S, 1)
    val[:, pa[:, None], js[None, :], js[None, :]] = pa[:, None].expand(P, S)
    stamp[:, pa[:, None], js[None, :], js[None, :]] = t + o
    task2 = {k: v.repeat_interleave(P * S, 0) for k, v in task.items()}
    return state(task2, val.view(R * P * S, S), stamp.view(R * P * S, S), t + 1, n_act)


def part_scores(W, S, V, task, rec, n_act, args):
    """Scores of the value part (R, P) and the cell part (R, S) of step rec by --credit, and the reference V."""
    R = task["x"].shape[0]
    ar = torch.arange(R, device=task["x"].device)
    if args.credit == "cf":
        sc = V.score(candidate_states(W, S, task, rec, n_act, off(args)))
        se, sw = sc[:R * W.P].view(R, W.P), sc[R * W.P:].view(R, S)
        return se, sw, torch.maximum(se.max(-1).values, sw.max(-1).values)
    G = V.score(grid_states(W, S, task, rec, n_act, off(args))).view(R, W.P, S)
    pv = (1 - args.eps_v) * rec["el"][ar, rec["e"]].softmax(-1) + args.eps_v / W.P       # the system's own value draw
    pc = (1 - args.eps_w) * rec["wl"].softmax(-1) + args.eps_w / S                       # and cell draw
    cf_v, cf_c = G[ar, :, rec["c"]], G[ar, rec["v"], :]
    mg_v, mg_c = (G * pc[:, None, :]).sum(-1), (G * pv[:, :, None]).sum(1)
    if args.credit == "marg":
        se, sw = mg_v, mg_c
    else:                                                                                  # two-player Shapley
        se, sw = (cf_v + mg_v) / 2, (cf_c + mg_c) / 2
    return se, sw, G.flatten(1).max(1).values


def target2(scores, args, vref=None):
    """As cells2.target2 with --tau_mode rel: range normalisation with a floor relative to the best candidate.
    Returns the target and a row weight: with --flat weight a row whose spread is below the floor counts in
    proportion (no signal, no update), with --flat soft every row counts fully (parts 2-4)."""
    ref = (scores.max(-1).values if vref is None else vref).clamp(min=args.v_floor)
    raw = scores.max(-1).values - scores.min(-1).values
    floor = args.tau_floor * ref
    spread = torch.maximum(raw.clamp(min=1e-12), floor)
    q = (scores / spread[:, None] / args.tau).softmax(-1)
    w = (raw / floor).clamp(max=1.0) if args.flat == "weight" else torch.ones_like(raw)
    return q, w


# ============================================================================================ V training
def lam_return(vals, lam):
    """vals: list over n = 1..H of V(s_t+n) (R,) -> lambda-return (R,), the last term gets the remaining weight."""
    H = len(vals)
    G = torch.zeros_like(vals[0])
    for n, v in enumerate(vals, 1):
        w = (1 - lam) * lam ** (n - 1) if n < H else lam ** (H - 1)
        G = G + w * v
    return G


def v_loss(V, entry, args):
    task, states, success, n_act, boot = entry["task"], entry["states"], entry["success"], entry["n_act"], entry["boot"]
    R = success.shape[0]
    Tn = len(states)
    st = {k: torch.cat([s[k] for s in states]) for k in states[0]}
    lg = V.logits(st)                                                            # (Tn * R, H)
    Hh = lg.shape[1]
    y = success.float().repeat(Tn)[:, None].expand(-1, Hh)
    wb = boot.float().repeat(Tn, 1)                                              # (Tn * R, H)
    lab = entry["labeled"].float().repeat(Tn)[:, None]                           # success known only where checked
    wl = wb * lab
    mc = (F.binary_cross_entropy_with_logits(lg, y, reduction="none") * wl).sum() / wl.sum().clamp(min=1)
    loss, out = mc, {"v_mc": mc.item()}
    if args.bellman > 0 and Tn > 1:
        p = torch.sigmoid(lg).view(Tn, R, Hh)
        wbb = (wb if args.unlabeled == "imagine" else wl).view(Tn, R, Hh)[:-1]
        bell = (((p[:-1] - p[1:].detach()) ** 2) * wbb).sum() / wbb.sum().clamp(min=1)
        loss = loss + args.bellman * bell
        out["v_bell"] = bell.item()
    for key in ("br", "lam"):
        if key in entry:
            s2, lab, b2 = entry[key]
            l2 = V.logits(s2)
            w2 = b2.float()
            e2 = (F.binary_cross_entropy_with_logits(l2, lab[:, None].expand(-1, Hh), reduction="none") * w2).sum() / w2.sum().clamp(min=1)
            loss = loss + args.w_extra * e2
            out[f"v_{key}"] = e2.item()
    return loss, out


def extra_labels(W, S, actor, V, task, recs, n_act, args, gen, kinds, counters, boot):
    """Branch (br) or imagine (lam) from one random step of a fraction of the episodes."""
    R = task["x"].shape[0]
    dev = task["x"].device
    n = max(1, int(R * args.x_frac))
    idx = torch.randperm(R, generator=gen, device=dev)[:n]
    t0 = int(torch.randint(0, n_act, (1,), generator=gen, device=dev))
    r0 = recs[t0]
    k = args.x_k
    tk = rep(sub(task, idx), k)
    start = (r0["val"][idx].repeat_interleave(k, 0), r0["stamp"][idx].repeat_interleave(k, 0), t0)
    with torch.no_grad():
        rr, succ, fval, fstamp = rollout(W, S, actor, tk, n_act, args, gen, start=start)
    counters["calls"] += n * k * (n_act - t0)
    base_state = state(sub(task, idx), r0["val"][idx], r0["stamp"][idx], t0, n_act)
    out = {}
    if "br" in kinds:
        counters["checks"] += n * k
        out["br"] = (base_state, succ.float().view(n, k).mean(1), boot[idx])
    if "lam" in kinds:
        with torch.no_grad():
            vals = []
            for j in range(1, len(rr)):
                vals.append(V.probs(state(tk, rr[j]["val"], rr[j]["stamp"], t0 + j, n_act)).mean(1))
            vals.append(V.probs(state(tk, fval, fstamp, n_act, n_act)).mean(1))
            G = lam_return(vals, args.lam).view(n, k).mean(1)
        out["lam"] = (base_state, G, boot[idx])
    return out


# ============================================================================================ metrics
def evaluate(W, S, actor, args, dev, n_act):
    tg = torch.Generator(device=dev).manual_seed(4321)
    task = make_tasks(W, args.test, tg, n_act)
    with torch.no_grad():
        recs, success, _, _ = rollout(W, S, actor, task, n_act, args, tg, greedy=True)
    per = [round((r["v"] == task["truth"][:, r["t"]]).float().mean().item(), 3) for r in recs]
    order = sum(per) / len(per)
    return {"n_act": n_act, "success": round(success.float().mean().item(), 4),
            "node_t_at_step_t": round(order, 4), "step_acc": per,
            "write_over_filled": round(torch.stack([r["over"] for r in recs]).float().mean().item(), 4),
            "write_over_prev": round(torch.stack([r["over_prev"] for r in recs[1:]]).float().mean().item(), 4)
            if len(recs) > 1 else None}


def v_metrics(W, S, actor, V, args, dev, n_act):
    """V at every step of sampled episodes against the share of successes of k real continuations."""
    tg = torch.Generator(device=dev).manual_seed(777)
    task = make_tasks(W, args.verr_test, tg, n_act)
    R = args.verr_test
    with torch.no_grad():
        recs, success, fval, fstamp = rollout(W, S, actor, task, n_act, args, tg)
        err, bias = [], []
        for t in range(n_act + 1):
            if t < n_act:
                st = state(task, recs[t]["val"], recs[t]["stamp"], t, n_act)
                k = args.verr_k
                start = (recs[t]["val"].repeat_interleave(k, 0), recs[t]["stamp"].repeat_interleave(k, 0), t)
                _, sk, _, _ = rollout(W, S, actor, rep(task, k), n_act, args, tg, start=start)
                ph = sk.float().view(R, k).mean(1)
            else:
                st = state(task, fval, fstamp, n_act, n_act)
                ph = success.float()
            v = V.probs(st).mean(1)
            err.append(round((v - ph).abs().mean().item(), 4))
            bias.append(round((v - ph).mean().item(), 4))
        vend = V.probs(state(task, fval, fstamp, n_act, n_act)).mean(1)
    mid = err[1:n_act] if n_act > 1 else err[:1]
    return {"v_err_by_step": err, "v_bias_by_step": bias, "v_err_mid": round(sum(mid) / len(mid), 4),
            "v_auc_end": C.auc(vend[success], vend[~success])}


# ============================================================================================ learning
def learn(args, W, log, dev, gen):
    S = args.S
    if args.start == "acc" and W.program != "chain":
        raise SystemExit("--start acc is for chains (every step: the last result and the next input)")
    actor = Actor(W, S, args).to(dev)
    vnet = None
    if args.arm == "score":
        vnet = actor if args.V == "same" else VNet(W, S, args).to(dev)
    V = Value(vnet, args) if vnet is not None else None
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    vopt = opt if args.V == "same" else (torch.optim.Adam(vnet.parameters(), lr=args.v_lr) if vnet is not None else None)
    kinds = set(args.vtrain.split("-"))
    n_act = 1 if args.curriculum else W.N
    curve, buf = [], []
    counters = {"calls": 0, "checks": 0}
    t0 = time.time()
    first = None
    trusted, auc_run, gate_n, trusted_at = n_act, None, 0, []        # lengths V is trusted on (the critic first)
    for step in range(1, args.updates + 1):
        G = args.group if args.arm == "rl" else 1
        n_ep = n_act                                   # mixed lengths: a share of the updates uses fewer steps
        if args.lengths == "uniform":
            n_ep = int(torch.randint(1, n_act + 1, (1,), generator=gen, device=dev))
        elif n_act > 1 and float(torch.rand(1, generator=gen, device=dev)) < args.mix:
            n_ep = int(torch.randint(1, n_act, (1,), generator=gen, device=dev))
        task = make_tasks(W, args.batch // G, gen, n_ep)
        if G > 1:
            task = rep(task, G)
        R = task["x"].shape[0]
        ar = torch.arange(R, device=dev)
        with torch.no_grad():
            recs, success, fval, fstamp = rollout(W, S, actor, task, n_ep, args, gen)
        counters["calls"] += R * n_ep
        labeled = torch.ones(R, dtype=torch.bool, device=dev) if args.check_frac >= 1 else \
            torch.rand(R, generator=gen, device=dev) < args.check_frac
        counters["checks"] += int(labeled.sum())
        stats = {"train_success": success.float().mean().item(), "n_ep": n_ep}
        losses = []
        wsum = {"e": 0.0, "w": 0.0}
        if args.arm == "rl":
            adv = success.float() - success.float().view(-1, G).mean(1).repeat_interleave(G)
            for r in recs:
                rl, el, wl = actor.act(state(task, r["val"], r["stamp"], r["t"], n_ep))
                lp = (rl.log_softmax(-1).gather(1, r["e"][:, None]).squeeze(1)
                      + el[ar, r["e"]].log_softmax(-1).gather(1, r["v"][:, None]).squeeze(1)
                      + wl.log_softmax(-1).gather(1, r["c"][:, None]).squeeze(1))
                losses.append(-(adv * lp).mean())
        else:
            boot = (torch.rand(R, args.n_ens, generator=gen, device=dev) < 0.5) if args.n_ens > 1 else \
                torch.ones(R, 1, dtype=torch.bool, device=dev)
            states = [state(task, r["val"], r["stamp"], r["t"], n_ep) for r in recs] + \
                     [state(task, fval, fstamp, n_ep, n_ep)]
            entry = {"task": task, "states": states, "success": success, "n_act": n_ep, "boot": boot,
                     "labeled": labeled}
            if kinds & {"br", "lam"}:
                entry.update(extra_labels(W, S, actor, V, task, recs, n_ep, args, gen, kinds, counters, boot))
            buf.append(entry)
            del buf[:-args.v_buffer]
            for _ in range(args.v_steps):
                b = buf[int(torch.randint(0, len(buf), (1,), generator=gen, device=dev))]
                vloss, vout = v_loss(V, b, args)
                vopt.zero_grad(set_to_none=True)
                vloss.backward()
                torch.nn.utils.clip_grad_norm_(vnet.parameters(), 1.0)
                vopt.step()
            stats.update(vout)
            learn_actor = (n_ep <= trusted and not (args.gate_freeze and trusted < n_act)) or not args.gate
            if args.gate and n_ep > trusted:
                with torch.no_grad():
                    vend = V.probs(states[-1]).mean(1)
                a = C.auc(vend[success], vend[~success])
                if a is not None:
                    auc_run = a if auc_run is None else 0.9 * auc_run + 0.1 * a
                gate_n += 1
                stats["gate_auc"] = auc_run if auc_run is not None else 0.0
                if (gate_n >= args.gate_min and auc_run is not None and auc_run >= args.gate_auc) or gate_n >= args.gate_max:
                    trusted = n_ep
                    trusted_at.append({"nodes": n_ep, "step": step, "auc": auc_run, "updates_waited": gate_n})
                    log(f"V trusted on {n_ep} nodes after {gate_n} updates (running AUC {auc_run})")
            for r in (recs if learn_actor else []):
                with torch.no_grad():
                    se, sw, vref = part_scores(W, S, V, task, r, n_ep, args)
                    qe, we = target2(se, args, vref)
                    qw, ww = target2(sw, args, vref)
                    ev = r["el"].argmax(-1)                                             # each expert's value
                    qr, wr = target2(se.gather(1, ev), args, vref)
                    wsum["e"] += float(we.mean()) / len(recs)
                    wsum["w"] += float(ww.mean()) / len(recs)
                rl, el, wl = actor.act(state(task, r["val"], r["stamp"], r["t"], n_ep))
                losses.append(-(ww * (qw * wl.log_softmax(-1)).sum(-1)).mean())
                if args.train_steps == "last" and r["t"] != n_ep - 1:
                    continue                                   # experts learn where V judges the end of the episode
                losses.append(-(we * (qe * el[ar, r["e"]].log_softmax(-1)).sum(-1)).mean())
                losses.append(-(wr * (qr * rl.log_softmax(-1)).sum(-1)).mean())
                frac = F.one_hot(r["e"], args.experts).float().mean(0)
                losses.append(args.balance * args.experts * (frac * rl.softmax(-1).mean(0)).sum())
        if losses:
            loss = sum(losses) / len(losses)
            if torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt.step()
            stats["loss"] = loss.item()
        if args.arm != "rl":
            stats["w_expert"], stats["w_writer"] = wsum["e"], wsum["w"]
        if step % args.log_every == 0 or step == args.updates:
            sec = (time.time() - t0) / step
            log(f"step {step}/{args.updates} ({sec:.3f}s/step, ~{sec * (args.updates - step) / 60:.0f} min left): "
                f"nodes {n_act}, calls {counters['calls']}, checks {counters['checks']}, "
                + ", ".join(f"{k} {v:.4f}" for k, v in stats.items()))
        if step % args.eval_every == 0 or step == args.updates:
            ev = evaluate(W, S, actor, args, dev, n_act)
            full = evaluate(W, S, actor, args, dev, W.N) if n_act < W.N else ev
            vm = v_metrics(W, S, actor, V, args, dev, n_act) if V is not None and step % args.verr_every == 0 else None
            curve.append({"step": step, "nodes": n_act, "test": ev, "test_all": full, "v": vm,
                          "calls": counters["calls"], "checks": counters["checks"]})
            log(f"step {step} TEST nodes {n_act}: {ev}; all {W.N} nodes: {full}" + (f"; V: {vm}" if vm else ""))
            if first is None and full["success"] >= 0.9:
                first = {"step": step, "calls": counters["calls"], "checks": counters["checks"]}
            if args.curriculum and ev["success"] >= args.curr_success and n_act < W.N:
                n_act += 1
                auc_run, gate_n = None, 0
                log(f"curriculum: {n_act} active nodes")
    final = evaluate(W, S, actor, args, dev, W.N)
    vfin = v_metrics(W, S, actor, V, args, dev, W.N) if V is not None else None
    log(f"FINAL all {W.N} nodes: {final}; V: {vfin}")
    return {"curve": curve, "final": final, "final_v": vfin, "reached_nodes": n_act, "first_all_nodes_0.9": first,
            "trusted_at": trusted_at,
            "calls": counters["calls"], "checks": counters["checks"]}


# ============================================================================================ summary / check
def summary(folder: Path):
    groups = {}
    for p in sorted(folder.glob("nc_*.json")):
        groups.setdefault(p.stem.rsplit("_s", 1)[0], []).append(json.loads(p.read_text())["result"])
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        fin = [r["final"]["success"] for r in rs]
        first = [r["first_all_nodes_0.9"]["step"] if r["first_all_nodes_0.9"] else None for r in rs]
        calls = [r["first_all_nodes_0.9"]["calls"] if r["first_all_nodes_0.9"] else None for r in rs]
        checks = [r["first_all_nodes_0.9"]["checks"] if r["first_all_nodes_0.9"] else None for r in rs]
        verr = [r["final_v"]["v_err_mid"] if r.get("final_v") else None for r in rs]
        lines.append(f"{key:40s} success {sum(fin) / len(fin):.3f} {fin} nodes {[r['reached_nodes'] for r in rs]} "
                     f"first all>=0.9 {first} calls {calls} checks {checks} V err mid {verr} "
                     f"over_prev {[r['final']['write_over_prev'] for r in rs]} "
                     f"step_acc {[r['final'].get('step_acc') for r in rs]}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary_nocheat.txt").write_text(text + "\n")


def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    args = parse(["--d", "32", "--width", "32"])
    W = C.World(7, 3, "chain", 3, 1, dev)
    actor = Actor(W, 2, args)
    task = make_tasks(W, 5, gen, 3)
    recs, success, fval, fstamp = rollout(W, 2, actor, task, 3, args, gen)
    assert len(recs) == 3 and success.shape == (5,)
    # the cells after the rollout hold exactly the written values with their steps
    for r in recs:
        hit = (fstamp == r["t"])
        if hit.any():
            assert ((fval == r["v"][:, None]) | ~hit).all()
    cs = candidate_states(W, 2, task, recs[1], 3)
    assert cs["val"].shape == (5 * (7 + 2), 2) and (cs["t"] == 2).all()
    ve = cs["val"][:35].view(5, 7, 2)
    for b in range(5):
        c = int(recs[1]["c"][b])
        assert (ve[b, :, c] == torch.arange(7)).all() and (ve[b, :, 1 - c] == recs[1]["val"][b, 1 - c]).all()
    vw = cs["val"][35:].view(5, 2, 2)
    for b in range(5):
        for j in range(2):
            assert vw[b, j, j] == recs[1]["v"][b]
    assert abs(float(lam_return([torch.tensor([1.0]), torch.tensor([0.0])], 0.8)) - 0.2) < 1e-6
    # the grid holds every (value, cell) pair; its row at the played cell / value = the cf candidates
    gs = grid_states(W, 2, task, recs[1], 3)
    gv = gs["val"].view(5, 7, 2, 2)
    for b in range(5):
        for v in range(7):
            for j in range(2):
                assert gv[b, v, j, j] == v and (gv[b, v, j, 1 - j] == recs[1]["val"][b, 1 - j]).all()
    a2 = parse(["--d", "32", "--width", "32", "--credit", "cf"])
    Vv = Value(VNet(W, 2, a2), a2)
    with torch.no_grad():
        se, sw, _ = part_scores(W, 2, Vv, task, recs[1], 3, a2)
        a2.credit = "marg"
        me, mw, _ = part_scores(W, 2, Vv, task, recs[1], 3, a2)
        a2.credit = "shap"
        he, hw, _ = part_scores(W, 2, Vv, task, recs[1], 3, a2)
    assert torch.allclose((se + me) / 2, he, atol=1e-5) and torch.allclose((sw + mw) / 2, hw, atol=1e-5)
    # V does not see the clock by default; with --v_clock 1 it does
    st1 = state(task, recs[1]["val"], recs[1]["stamp"], 1, 3)
    st2 = dict(st1, t=torch.full_like(st1["t"], 0), rem=torch.full_like(st1["rem"], 2))
    with torch.no_grad():
        assert torch.allclose(Vv.probs(st1), Vv.probs(st2))
        a3 = parse(["--d", "32", "--width", "32", "--v_clock", "1"])
        V3 = Value(VNet(W, 2, a3), a3)
        assert not torch.allclose(V3.probs(st1), V3.probs(st2))
    # the system's view of a step does not depend on how many nodes are asked (V's does)
    actor2 = Actor(W, 2, a2)
    t1 = dict(task, act=(torch.arange(3)[None] < 1).long().expand(5, -1))
    t2 = dict(task, act=(torch.arange(3)[None] < 2).long().expand(5, -1))
    e0 = empty_cells(W, 2, 5, dev)
    with torch.no_grad():
        assert all(torch.allclose(x, y) for x, y in zip(actor2.act(state(t1, *e0, 0, 1)), actor2.act(state(t2, *e0, 0, 2))))
        assert not torch.allclose(Vv.probs(state(t1, *e0, 0, 1)), Vv.probs(state(t2, *e0, 0, 2)))
    # rows without spread get no weight; a full spread gets weight 1
    q, w = target2(torch.tensor([[0.5, 0.5, 0.5], [0.9, 0.0, 0.1]]), a2)
    assert float(w[0]) == 0.0 and float(w[1]) == 1.0 and int(q[1].argmax()) == 0
    print("check: rollouts write what they record; candidate states change exactly one cell; lambda-return; the "
          "(value, cell) grid agrees with the cf candidates; shap = (cf + marg) / 2; V blind to the clock; the "
          "system's step input independent of the length; flat rows weigh 0")
    log = Log(None)
    for extra in (["--V", "sep", "--vtrain", "mc"], ["--V", "same", "--vtrain", "mc-br-ens"],
                  ["--V", "sep", "--vtrain", "mc-lam", "--program", "tree", "--S", "2"],
                  ["--V", "same", "--vtrain", "mc-br-lam", "--S", "1"], ["--arm", "rl"],
                  ["--V", "same", "--credit", "shap"], ["--V", "sep", "--credit", "marg", "--program", "tree"],
                  ["--V", "same", "--check_frac", "0.5", "--unlabeled", "imagine"],
                  ["--V", "sep", "--check_frac", "0.25", "--unlabeled", "drop", "--credit", "shap"],
                  ["--V", "same", "--credit", "cf", "--v_clock", "1", "--flat", "soft", "--mix", "0"],
                  ["--V", "sep", "--mix", "1.0", "--program", "tree", "--S", "2"],
                  ["--V", "same", "--vtrain", "mc-br", "--start", "acc", "--train_steps", "last", "--lengths", "uniform"],
                  ["--V", "sep", "--vtrain", "mc-lam", "--start", "acc", "--S", "1", "--credit", "shap"],
                  ["--V", "same", "--program", "tree", "--train_steps", "last", "--lengths", "uniform"]):
        a = parse(["--updates", "4", "--batch", "16", "--test", "32", "--verr_test", "8", "--verr_k", "2",
                   "--eval_every", "2", "--verr_every", "2", "--log_every", "1", "--nodes", "3", "--S", "3",
                   "--d", "32", "--width", "32", "--curr_success", "0.0"] + extra)
        W = C.World(a.P, a.ops, a.program, a.nodes, 1, dev)
        learn(a, W, log, dev, torch.Generator().manual_seed(1))
        print(f"check: {' '.join(extra)} ran")
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/cells5")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--P", type=int, default=7)
    p.add_argument("--ops", type=int, default=3)
    p.add_argument("--program", choices=["chain", "tree"], default="chain")
    p.add_argument("--nodes", type=int, default=3)
    p.add_argument("--S", type=int, default=3, help="work cells")
    p.add_argument("--arm", choices=["score", "rl"], default="score")
    p.add_argument("--V", choices=["sep", "same"], default="sep")
    p.add_argument("--vtrain", default="mc", help="mc, br, lam, ens joined by '-'")
    p.add_argument("--bellman", type=float, default=1.0)
    p.add_argument("--credit", choices=["cf", "marg", "shap"], default="marg", help="credit of a step's parts")
    p.add_argument("--v_clock", type=int, default=0, help="1: V sees the clock (the first cells5 run)")
    p.add_argument("--mix", type=float, default=0.3, help="share of updates with fewer steps than n_act")
    p.add_argument("--act_rem", type=int, default=0, help="1: the system also sees how many steps are left (cells5)")
    p.add_argument("--act_flags", type=int, default=0, help="1: the system also sees which ops are asked")
    p.add_argument("--act_ops", choices=["read", "all"], default="read",
                   help="read: at step t the system sees ops 0..t (later ones not read yet); all: every op")
    p.add_argument("--gate", type=int, default=1, help="the system learns a new length only once V predicts it")
    p.add_argument("--gate_auc", type=float, default=0.75)
    p.add_argument("--gate_min", type=int, default=20, help="updates of the new length before V can be trusted")
    p.add_argument("--gate_freeze", type=int, default=1, help="1: the system does not learn at all until then")
    p.add_argument("--v_private", type=int, default=2, help="--V same: V's own blocks on top of the shared trunk")
    p.add_argument("--v_share_grad", type=float, default=0.0, help="--V same: scale of V's gradient into the trunk")
    p.add_argument("--start", choices=["x", "acc"], default="x",
                   help="acc (chains): the first input starts in work cell 0, every step the same operation")
    p.add_argument("--train_steps", choices=["all", "last"], default="all",
                   help="last: experts and router learn only the last step of each episode (judged by V at its end)")
    p.add_argument("--lengths", choices=["mixed", "uniform"], default="mixed",
                   help="uniform: every update draws its length from 1..n_act")
    p.add_argument("--gate_max", type=int, default=1000)
    p.add_argument("--flat", choices=["weight", "soft"], default="weight", help="rows without spread: weight ~0 / soft")
    p.add_argument("--check_frac", type=float, default=1.0, help="share of episodes whose success is checked")
    p.add_argument("--unlabeled", choices=["drop", "imagine"], default="drop")
    p.add_argument("--x_frac", type=float, default=0.25, help="br / lam: share of episodes branched")
    p.add_argument("--x_k", type=int, default=4, help="br / lam: continuations per branched state")
    p.add_argument("--w_extra", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.8)
    p.add_argument("--n_ens", type=int, default=0, help="V heads (default: 5 with ens, else 1)")
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--tau_floor", type=float, default=0.05)
    p.add_argument("--v_floor", type=float, default=1e-3)
    p.add_argument("--balance", type=float, default=0.01)
    p.add_argument("--eps_v", type=float, default=0.1)
    p.add_argument("--eps_r", type=float, default=0.1)
    p.add_argument("--eps_w", type=float, default=0.1)
    p.add_argument("--curriculum", type=int, default=1)
    p.add_argument("--curr_success", type=float, default=0.8)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--test", type=int, default=1024)
    p.add_argument("--verr_test", type=int, default=256)
    p.add_argument("--verr_k", type=int, default=16)
    p.add_argument("--verr_every", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--v_lr", type=float, default=1e-3)
    p.add_argument("--v_steps", type=int, default=8)
    p.add_argument("--v_buffer", type=int, default=16)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=50)
    a = p.parse_args(argv)
    if a.n_ens == 0:
        a.n_ens = 5 if "ens" in a.vtrain.split("-") else 1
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
        args.name = f"nc_{args.program}{args.nodes}_S{args.S}_{args.V}_{args.vtrain}_s{args.seed}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    W = C.World(args.P, args.ops, args.program, args.nodes, 1, dev)
    res = learn(args, W, log, dev, gen)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": res}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
