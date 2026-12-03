"""Dreamer over the system's trajectories (2026-12-02, cells part 8). Design and hypotheses: NOTES_dreamer.md.

The author's design: the base system and the task stay (nocheat.py: registers without hints; transformer trunk,
router, experts, pointer writer; the answer is the value written at the last step); only the way it learns changes.
1. The system computes the full trajectory of each task greedily.
2. The Dreamer reads the trajectory (the task; per step the expert chosen, the cell written, the value written, and
   which of these are already changed) and proposes one change per pass: at step t write another value, use
   another expert or write into another cell.
3. The change is applied as a forced decision and the alternative branch is recomputed by the real system (the
   other steps decided by the system itself); the instant reward is the difference of the errors, r = error
   before the change - error after it. Error = the ordinary error at the end: -log p(right answer) given by the
   producer of the final value (the last expert's softmax; a forced final value gives p = 1 or 0), p >= 1e-3. The
   error is used only here (and the world model predicts it, so the Dreamer can imagine r without recomputing).
   K passes per trajectory; changes accumulate. The result depends only on the set of forced decisions, so the
   passes commute (Shapley over them: a later, secondary experiment).
4. The Dreamer is Hafner's design: a world model learned from real experience, behaviour learned in imagination.
   World model: an encoder turns a trajectory into latent tokens; dynamics predict the latent tokens after a change;
   heads predict the outcome and reconstruct the trajectory's content; it learns from the real recomputations (a
   replay of recent batches). Actor (which change) and critic learn on imagined chains of K changes rolled out by
   the world model from real trajectories; the real passes use the actor and collect the data (the first --prefill
   updates use random changes, as Dreamer's prefill: an untrained world model would only mislead the actor). The
   Dreamer never sees the right answer (only rewards from the recomputations).
5. The system learns from the changes the recomputation confirmed (r > 0), weighted by 1 - exp(-r) (in (0, 1);
   = 1 - p_before / p_after): unconfirmed proposals of a still-learning Dreamer are mostly wrong.
   a value change teaches the experts (--teach prev: only the expert that produced the value; --teach all: the
   error at that step goes back through all earlier steps, the cells holding straight-through one-hots); an expert
   change teaches the router, a cell change the writer. --end w: also the ordinary error at the end (cross-entropy
   of the last step on the right answer through the whole chain) with weight w (the author: a smaller rate).
References: --proposer random (the same number of real recomputations with random changes); --proposer none
(no changes at all: the system learns by the ordinary end error only, --end > 0).
Test of the Dreamer without any learning (the author's): on fresh tasks the frozen Dreamer proposes K changes, the
alternative chains are computed, and its effect is measured (error reduction, tasks made right, how well its imagined
error change predicts the real one); neither the Dreamer nor the system learns there (dreamer_test).
  python dreamer.py --check          CPU, seconds
  python dreamer.py --summary DIR     tables (dr_* jobs)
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
import nocheat as NC
from runlog import Log, code_version

TYPES = ("v", "e", "c")                              # change: value, expert, cell


# ============================================================================================ the system
def sys_act(actor, st, soft=None, soft_stamp=None):
    """nocheat.Actor.act (the system's view), with the work cells given as distributions (soft: (R, S, P + 1),
    straight-through one-hots in a replay) when not None. Identical to actor.act(st) when soft is None (checked)."""
    tr = actor.trunk
    x, op = st["x"], st["op"]
    T, pos = tr.typ.weight, tr.pos.weight
    rem = st["rem"] if tr.act_rem else torch.full_like(st["rem"], tr.none)
    toks = [(tr.clk(st["t"]) + tr.rem(rem) + T[0])[:, None]]
    toks.append(tr.val(x) + pos[:x.shape[1]] + T[2])
    if tr.act_ops == "read":
        later = torch.arange(op.shape[1], device=op.device)[None] > st["t"][:, None]
        op = torch.where(later, torch.full_like(op, tr.n_ops), op)
    opt = tr.opv(op) + pos[:op.shape[1]] + T[3]
    if tr.act_flags:
        opt = opt + tr.actv(st["act"])
    toks.append(opt)
    cell = tr.val(st["val"]) if soft is None else soft @ tr.val.weight
    stamp = tr.stamp(st["stamp"]) if soft_stamp is None else soft_stamp @ tr.stamp.weight   # soft: written softly
    toks.append(cell + stamp + pos[:st["val"].shape[1]] + T[4])
    h = torch.cat(toks, 1)
    for b in tr.blocks:
        h = b(h)
    h = tr.ln(h)
    h0, hw = h[:, 0], h[:, -actor.S:]
    z = F.gelu(torch.einsum("rd,edw->rew", h0, actor.w1) + actor.b1)
    z = F.gelu(torch.einsum("rew,ewv->rev", z, actor.w2) + actor.b2)
    el = torch.einsum("rew,ewp->rep", z, actor.w3) + actor.b3
    wl = (actor.wq(h0)[:, None] * actor.wk(hw)).sum(-1) / math.sqrt(h0.shape[-1])
    return actor.router(h0), el, wl


def no_force(R, N, dev):
    return {k: torch.full((R, N), -1, dtype=torch.long, device=dev) for k in TYPES}


def run(W, S, actor, task, n, forced, args, st_grad=False):
    """Greedy run of the system with forced decisions (forced[type][r, t] >= 0). st_grad: the cells hold
    straight-through one-hots (forward = the hard value), so a loss at a later step reaches earlier experts.
    Returns per-step records, the error at the end (-log p of the right answer given by the producer of the final
    value, p >= 1e-3) and success."""
    R = task["x"].shape[0]
    dev = task["x"].device
    P = W.P
    ar = torch.arange(R, device=dev)
    val, stamp = NC.start_cells(W, S, task, args)
    o = NC.off(args)
    soft = F.one_hot(val, P + 1).float() if st_grad else None
    recs = []
    for t in range(n):
        st = NC.state(task, val, stamp, t, n)
        rl, el, wl = sys_act(actor, st, soft)
        fv, fe, fc = forced["v"][:, t], forced["e"][:, t], forced["c"][:, t]
        e = torch.where(fe >= 0, fe, rl.argmax(-1))
        lg = el[ar, e]
        v = torch.where(fv >= 0, fv, lg.argmax(-1))
        c = torch.where(fc >= 0, fc, wl.argmax(-1))
        recs.append({"t": t, "val": val, "stamp": stamp, "e": e, "v": v, "c": c, "lg": lg, "rl": rl, "wl": wl})
        if st_grad:
            hard = F.one_hot(v, P + 1).float()
            p = F.pad(lg.softmax(-1), (0, 1))
            stv = torch.where((fv >= 0)[:, None], hard, hard + p - p.detach())     # a forced value has no producer
            soft = soft.clone()
            soft[ar, c] = stv
        val, stamp = val.clone(), stamp.clone()
        val[ar, c] = v
        stamp[ar, c] = t + o
    last = recs[-1]
    truth = task["truth"][:, n - 1]
    p = torch.where(forced["v"][:, n - 1] >= 0, (last["v"] == truth).float(),
                    last["lg"].softmax(-1).gather(1, truth[:, None]).squeeze(1))
    err = -torch.log(p.clamp(min=1e-3))                                         # the ordinary error at the end
    return recs, err, last["v"] == truth


def contents(W, S, args, recs, forced, n):
    """What the Dreamer reads per step (R, N): expert, cell, value (inactive steps: E, S, P) and forced flags."""
    R = recs[0]["v"].shape[0]
    dev = recs[0]["v"].device
    N = W.N
    e = torch.full((R, N), args.experts, dtype=torch.long, device=dev)
    c = torch.full((R, N), S, dtype=torch.long, device=dev)
    v = torch.full((R, N), W.P, dtype=torch.long, device=dev)
    for r in recs:
        e[:, r["t"]], c[:, r["t"]], v[:, r["t"]] = r["e"], r["c"], r["v"]
    fl = (forced["v"] >= 0).long() + 2 * (forced["e"] >= 0).long() + 4 * (forced["c"] >= 0).long()
    return {"e": e, "c": c, "v": v, "fl": fl, "n": n}


# ============================================================================================ the Dreamer
class Dreamer(nn.Module):
    """World model (encoder, dynamics, outcome, reconstruction), actor and critic over latent trajectory tokens.
    Tokens: [cls, x_0..x_n_in-1, op_0..op_N-1 (with 'asked' flags), step_0..step_N-1]."""

    def __init__(self, W, S, args):
        super().__init__()
        d, N, P, O, E = args.dd, W.N, W.P, W.O, args.experts
        self.N, self.P, self.E, self.S = N, P, E, S
        self.A = P + E + S                               # changes per step: a value, an expert or a cell
        self.cls = nn.Parameter(torch.zeros(d))
        self.typ = nn.Embedding(4, d)                    # cls, x, op, step
        self.pos = nn.Embedding(max(W.n_in, N), d)
        self.xv, self.opv, self.actv = nn.Embedding(P, d), nn.Embedding(O, d), nn.Embedding(2, d)
        self.ev, self.cv, self.vv = nn.Embedding(E + 1, d), nn.Embedding(S + 1, d), nn.Embedding(P + 1, d)
        self.fl = nn.Embedding(8, d)
        self.enc = nn.ModuleList([NC.Block(d, args.heads) for _ in range(args.dl)])
        self.enc_ln = nn.LayerNorm(d)
        self.ed_step, self.ed_type = nn.Embedding(N, d), nn.Embedding(3, d)
        self.ed_ch = nn.Embedding(self.A, d)             # the new choice, in the per-step change layout
        self.dyn = nn.ModuleList([NC.Block(d, args.heads) for _ in range(args.dl)])
        self.dyn_ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)                       # predicted error at the end
        self.rec = nn.Linear(d, E + S + P)               # reconstruction: expert, cell, value of a step
        self.pi = nn.Linear(d, self.A)                   # actor: per step, logits of each change
        self.vf = nn.Linear(d, 1)                        # critic: expected further improvement

    def encode(self, task, cont):
        x, op = task["x"], task["op"]
        R, N = x.shape[0], op.shape[1]
        T, pos = self.typ.weight, self.pos.weight
        toks = [(self.cls + T[0])[None, None].expand(R, 1, -1), self.xv(x) + pos[:x.shape[1]] + T[1],
                self.opv(op) + self.actv(task["act"]) + pos[:N] + T[2],
                self.ev(cont["e"]) + self.cv(cont["c"]) + self.vv(cont["v"]) + self.fl(cont["fl"]) + pos[:N] + T[3]]
        h = torch.cat(toks, 1)
        for b in self.enc:
            h = b(h)
        return self.enc_ln(h)

    def dynamics(self, z, t, j):
        """Latent tokens after the change j (index in the per-step layout) at step t."""
        ty = torch.where(j < self.P, 0, torch.where(j < self.P + self.E, 1, 2))
        tok = self.ed_step(t) + self.ed_type(ty) + self.ed_ch(j)
        h = torch.cat([z, tok[:, None]], 1)
        for b in self.dyn:
            h = b(h)
        return self.dyn_ln(h)[:, :-1]

    def steps(self, z):
        return z[:, -self.N:]

    def outcome(self, z):
        return self.out(z[:, 0]).squeeze(-1)

    def critic(self, z):
        return self.vf(z[:, 0]).squeeze(-1)

    def recon(self, z):
        r = self.rec(self.steps(z))
        return r[..., :self.E], r[..., self.E:self.E + self.S], r[..., self.E + self.S:]

    def policy(self, z, mask):
        lg = self.pi(self.steps(z)).flatten(1)          # (R, N * A)
        return lg.masked_fill(~mask, -1e9)


def change_mask(dr, n, fl, cur_e, cur_c, cur_v):
    """Valid changes (R, N * A): an active step, a decision not changed yet, a choice other than the current one."""
    R = fl.shape[0]
    dev = fl.device
    N, P, E, S = dr.N, dr.P, dr.E, dr.S
    active = (torch.arange(N, device=dev) < n)[None, :, None]
    fv, fe, fc = (fl & 1) > 0, (fl & 2) > 0, (fl & 4) > 0
    mv = ~fv[..., None] & (torch.arange(P, device=dev)[None, None] != cur_v[..., None])
    me = ~fe[..., None] & (torch.arange(E, device=dev)[None, None] != cur_e[..., None])
    mc = ~fc[..., None] & (torch.arange(S, device=dev)[None, None] != cur_c[..., None])
    return (torch.cat([mv, me, mc], -1) & active).flatten(1)


def decode(dr, idx):
    t, j = idx // dr.A, idx % dr.A
    ty = torch.where(j < dr.P, 0, torch.where(j < dr.P + dr.E, 1, 2))
    ch = torch.where(ty == 0, j, torch.where(ty == 1, j - dr.P, j - dr.P - dr.E))
    return t, j, ty, ch


def apply_change(forced, t, ty, ch):
    out = {k: v.clone() for k, v in forced.items()}
    ar = torch.arange(t.shape[0], device=t.device)
    for i, k in enumerate(TYPES):
        m = ty == i
        out[k][ar[m], t[m]] = ch[m]
    return out


def flag_bits(ty):
    return torch.where(ty == 0, 1, torch.where(ty == 1, 2, 4))


# ============================================================================================ learning
def wm_loss(dr, b):
    """World model on real recomputations: the error of both trajectories, the error and latent tokens after the
    change (dynamics; the real latent as a fixed target), reconstruction of both trajectories' content."""
    task, c0, c1 = b["task"], b["c0"], b["c1"]
    z0, z1 = dr.encode(task, c0), dr.encode(task, c1)
    zp = dr.dynamics(z0, b["t"], b["j"])
    lo = (F.smooth_l1_loss(dr.outcome(z0), b["y0"]) + F.smooth_l1_loss(dr.outcome(z1), b["y1"])
          + F.smooth_l1_loss(dr.outcome(zp), b["y1"]))
    ld = F.mse_loss(zp, z1.detach())
    lr = 0.0
    for z, c in ((z0, c0), (z1, c1)):
        re, rc, rv = dr.recon(z)
        act = c["e"] < dr.E
        lr = lr + (F.cross_entropy(re[act], c["e"][act]) + F.cross_entropy(rc[act], c["c"][act])
                   + F.cross_entropy(rv[act], c["v"][act]))
    loss = lo + ld + lr
    return loss, {"wm_out": lo.item() / 3, "wm_dyn": ld.item(), "wm_rec": lr.item() / 6}


def imagine(dr, task, cont, n, args):
    """Actor and critic on imagined chains of K changes from real trajectories (the world model fixed)."""
    with torch.no_grad():
        z = dr.encode(task, cont)
    fl = cont["fl"].clone()
    logps, ents, vals, rews = [], [], [], []
    for _ in range(args.K):
        with torch.no_grad():
            re, rc, rv = dr.recon(z)
            mask = change_mask(dr, n, fl, re.argmax(-1), rc.argmax(-1), rv.argmax(-1))
        dist = torch.distributions.Categorical(logits=dr.policy(z.detach(), mask))
        idx = dist.sample()
        logps.append(dist.log_prob(idx))
        ents.append(dist.entropy())
        vals.append(dr.critic(z.detach()))
        t, j, ty, _ = decode(dr, idx)
        with torch.no_grad():
            z2 = dr.dynamics(z, t, j)
            rews.append(dr.outcome(z) - dr.outcome(z2))                    # imagined error reduction
        ar = torch.arange(t.shape[0], device=t.device)
        fl = fl.clone()
        fl[ar, t] = fl[ar, t] | flag_bits(ty)
        z = z2
    G, ret = torch.zeros_like(rews[0]), []
    for r in reversed(rews):
        G = r + G
        ret.insert(0, G)
    la = -sum(((g - v.detach()) * lp).mean() for g, v, lp in zip(ret, vals, logps)) \
        - args.ent * sum(e.mean() for e in ents)
    lc = sum(((v - g) ** 2).mean() for g, v in zip(ret, vals))
    return la + lc, {"imag_gain": float(sum(r.mean() for r in rews)), "entropy": float(sum(e.mean() for e in ents) / len(ents))}


def teach_loss(W, S, actor, task, n, forced, recs, t, ty, ch, w, args):
    """The system learns a confirmed change (rows with w > 0): a value change teaches the expert (prev: only the
    expert that produced it; all: through the chain), an expert change the router, a cell change the writer."""
    R = task["x"].shape[0]
    dev = task["x"].device
    rows = w > 0
    if not rows.any():
        return None
    loss = torch.zeros((), device=dev)
    if args.teach == "all" and ((ty == 0) & rows).any():
        rr, _, _ = run(W, S, actor, task, n, forced, args, st_grad=True)       # same decisions, gradients through
        lg = torch.stack([r["lg"] for r in rr], 1)                             # (R, n, P)
        m = (ty == 0) & rows
        ar = torch.arange(R, device=dev)
        ce = F.cross_entropy(lg[ar, t.clamp(max=n - 1)][m], ch[m], reduction="none")
        loss = loss + (w[m] * ce).sum() / R
    for s in range(n):
        m = rows & (t == s)
        if not m.any():
            continue
        r = recs[s]
        st = NC.state(task, r["val"], r["stamp"], s, n)
        rl, el, wl = sys_act(actor, {k: v[m] for k, v in st.items()})
        mv, me, mc = (ty[m] == 0), (ty[m] == 1), (ty[m] == 2)
        ws = w[m]
        if args.teach == "prev" and mv.any():
            lg = el[torch.arange(int(m.sum()), device=dev), r["e"][m]]
            loss = loss + (ws[mv] * F.cross_entropy(lg[mv], ch[m][mv], reduction="none")).sum() / R
        if me.any():
            loss = loss + (ws[me] * F.cross_entropy(rl[me], ch[m][me], reduction="none")).sum() / R
        if mc.any():
            loss = loss + (ws[mc] * F.cross_entropy(wl[mc], ch[m][mc], reduction="none")).sum() / R
    return loss


def evaluate(W, S, actor, args, dev, n):
    tg = torch.Generator(device=dev).manual_seed(4321)
    task = NC.make_tasks(W, args.test, tg, n)
    with torch.no_grad():
        recs, y, succ = run(W, S, actor, task, n, no_force(args.test, W.N, dev), args)
    per = [round((r["v"] == task["truth"][:, r["t"]]).float().mean().item(), 3) for r in recs]
    return {"n": n, "success": round(succ.float().mean().item(), 4), "y": round(y.mean().item(), 4), "step_acc": per}


def dreamer_test(W, S, actor, dr, args, dev, n):
    """The Dreamer tested without any learning (the author's): on fresh tasks the frozen Dreamer proposes K changes
    (its most likely ones), the alternative chains are computed by the frozen system, and we measure the error
    reduction, the tasks made right, the world model's error prediction (AUC for success; correlation with the
    real error) and how well the imagined error change of each proposal predicts the real one."""
    tg = torch.Generator(device=dev).manual_seed(99)
    task = NC.make_tasks(W, 512, tg, n)
    with torch.no_grad():
        forced = no_force(512, W.N, dev)
        recs, y, succ = run(W, S, actor, task, n, forced, args)
        cont = contents(W, S, args, recs, forced, n)
        z = dr.encode(task, cont)
        pe = dr.outcome(z)
        auc = C.auc(-pe[succ], -pe[~succ])
        err_corr = float(torch.corrcoef(torch.stack([pe, y]))[0, 1]) if pe.std() > 0 and y.std() > 0 else None
        y0, fixed = y.clone(), torch.zeros_like(succ)
        pred, real = [], []
        for _ in range(args.K):
            z = dr.encode(task, cont)
            mask = change_mask(dr, n, cont["fl"], cont["e"], cont["c"], cont["v"])
            idx = dr.policy(z, mask).argmax(-1)
            t, j, ty, ch = decode(dr, idx)
            pred.append(dr.outcome(z) - dr.outcome(dr.dynamics(z, t, j)))
            forced = apply_change(forced, t, ty, ch)
            recs, y2, succ2 = run(W, S, actor, task, n, forced, args)
            real.append(y - y2)
            cont = contents(W, S, args, recs, forced, n)
            y, fixed = y2, fixed | succ2
        p, r = torch.cat(pred), torch.cat(real)
        corr = float(torch.corrcoef(torch.stack([p, r]))[0, 1]) if p.std() > 0 and r.std() > 0 else None
    return {"err_before": round(float(y0.mean()), 4), "err_reduction": round(float((y0 - y).mean()), 4),
            "base_success": round(float(succ.float().mean()), 4), "right_after_K": round(float(fixed.float().mean()), 4),
            "wm_auc": auc, "wm_err_corr": err_corr, "imag_real_corr": corr}


def learn(args, W, log, dev, gen):
    S = args.S
    actor = NC.Actor(W, S, args).to(dev)
    dr = Dreamer(W, S, args).to(dev)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    dopt = torch.optim.Adam(dr.parameters(), lr=args.d_lr)
    n_act = 1 if args.curriculum else W.N
    buf, curve, first, t0 = [], [], None, time.time()
    counters = {"runs": 0}
    for step in range(1, args.updates + 1):
        n = int(torch.randint(1, n_act + 1, (1,), generator=gen, device=dev)) if args.curriculum else W.N
        B = args.batch
        task = NC.make_tasks(W, B, gen, n)
        forced = no_force(B, W.N, dev)
        with torch.no_grad():
            recs, y, succ = run(W, S, actor, task, n, forced, args)               # y: the error at the end
        cont = contents(W, S, args, recs, forced, n)
        cont0, y0 = cont, y
        stats = {"n": n, "base_success": float(succ.float().mean())}
        teach = []                                                               # confirmed changes this batch
        succ2 = succ
        for k in range(args.K if args.proposer != "none" else 0):               # real passes
            with torch.no_grad():
                mask = change_mask(dr, n, cont["fl"], cont["e"], cont["c"], cont["v"])
                if args.proposer == "dreamer" and step > args.prefill:
                    p = dr.policy(dr.encode(task, cont), mask).softmax(-1)
                    u = mask.float() / mask.float().sum(-1, keepdim=True)
                    p = (1 - args.eps) * p + args.eps * u
                else:
                    p = mask.float() / mask.float().sum(-1, keepdim=True)
                idx = torch.multinomial(p, 1, generator=gen).squeeze(1)
                t, j, ty, ch = decode(dr, idx)
                forced2 = apply_change(forced, t, ty, ch)
                recs2, y2, succ2 = run(W, S, actor, task, n, forced2, args)
                cont2 = contents(W, S, args, recs2, forced2, n)
            counters["runs"] += B
            r = y - y2                                                           # error before - error after
            buf.append({"task": task, "c0": cont, "c1": cont2, "t": t, "j": j, "y0": y, "y1": y2})
            teach.append((forced, recs, t, ty, ch, torch.where(r > 0, 1 - torch.exp(-r), torch.zeros_like(r))))
            stats[f"gain{k}"] = float(r.mean())
            stats[f"value_changes{k}"] = float((ty == 0).float().mean())
            forced, recs, y, cont = forced2, recs2, y2, cont2
        del buf[:-args.buffer]
        stats["success_after_K"] = float(succ2.float().mean())
        stats["confirmed"] = float(sum((tt[5] > 0).float().mean() for tt in teach) / max(1, len(teach)))
        stats["err_before"], stats["err_after_K"] = float(y0.mean()), float(y.mean())
        # the world model on real recomputations, then actor and critic in imagination
        if args.proposer == "dreamer":
            for _ in range(args.wm_steps):
                bb = buf[int(torch.randint(0, len(buf), (1,), generator=gen, device=dev))]
                lw, wout = wm_loss(dr, bb)
                dopt.zero_grad(set_to_none=True)
                lw.backward()
                torch.nn.utils.clip_grad_norm_(dr.parameters(), 1.0)
                dopt.step()
            la, iout = imagine(dr, task, cont0, n, args)
            dopt.zero_grad(set_to_none=True)
            la.backward()
            torch.nn.utils.clip_grad_norm_(dr.parameters(), 1.0)
            dopt.step()
            stats.update(wout)
            stats.update(iout)
        # the system learns the confirmed changes (and the ordinary end error if --end > 0)
        losses = [teach_loss(W, S, actor, task, n, f, rc, t, ty, ch, w, args) for (f, rc, t, ty, ch, w) in teach]
        losses = [l for l in losses if l is not None]
        if args.end > 0:
            rr, _, _ = run(W, S, actor, task, n, no_force(B, W.N, dev), args, st_grad=True)
            losses.append(args.end * F.cross_entropy(rr[-1]["lg"], task["truth"][:, n - 1]))
        if losses:
            loss = sum(losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            stats["sys_loss"] = loss.item()
        if step % args.log_every == 0 or step == args.updates:
            sec = (time.time() - t0) / step
            log(f"step {step}/{args.updates} ({sec:.3f}s/step, ~{sec * (args.updates - step) / 60:.0f} min left): "
                f"nodes {n_act}, real runs {counters['runs']}, " + ", ".join(f"{k} {v:.4f}" for k, v in stats.items()))
        if step % args.eval_every == 0 or step == args.updates:
            ev = evaluate(W, S, actor, args, dev, n_act)
            full = evaluate(W, S, actor, args, dev, W.N) if n_act < W.N else ev
            dq = dreamer_test(W, S, actor, dr, args, dev, n_act) if args.proposer == "dreamer" else None
            curve.append({"step": step, "nodes": n_act, "test": ev, "test_all": full, "dreamer": dq,
                          "runs": counters["runs"]})
            log(f"step {step} TEST nodes {n_act}: {ev}; all {W.N}: {full}" + (f"; Dreamer: {dq}" if dq else ""))
            if first is None and full["success"] >= 0.9:
                first = {"step": step, "runs": counters["runs"]}
            if args.curriculum and ev["success"] >= args.curr_success and n_act < W.N:
                n_act += 1
                log(f"curriculum: {n_act} active nodes")
    final = evaluate(W, S, actor, args, dev, W.N)
    dfin = dreamer_test(W, S, actor, dr, args, dev, n_act) if args.proposer == "dreamer" else None
    log(f"FINAL all {W.N} nodes: {final}; Dreamer test at {n_act} nodes: {dfin}")
    return {"curve": curve, "final": final, "final_dreamer_test": dfin, "reached_nodes": n_act,
            "first_all_nodes_0.9": first, "runs": counters["runs"]}


# ============================================================================================ summary / check
def summary(folder: Path):
    groups = {}
    for p in sorted(folder.glob("dr_*.json")):
        groups.setdefault(p.stem.rsplit("_s", 1)[0], []).append(json.loads(p.read_text())["result"])
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        fin = [r["final"]["success"] for r in rs]
        first = [r["first_all_nodes_0.9"]["step"] if r["first_all_nodes_0.9"] else None for r in rs]
        dq = [(r.get("final_dreamer_test") or {}) for r in rs]
        lines.append(f"{key:40s} success {sum(fin) / len(fin):.3f} {fin} nodes {[r['reached_nodes'] for r in rs]} "
                     f"first all>=0.9 {first} step_acc {[r['final']['step_acc'] for r in rs]} | Dreamer test: error "
                     f"reduction {[d.get('err_reduction') for d in dq]} right after K {[d.get('right_after_K') for d in dq]} "
                     f"wm_auc {[d.get('wm_auc') for d in dq]} imagined~real {[d.get('imag_real_corr') for d in dq]}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary_dreamer.txt").write_text(text + "\n")


def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    a = parse(["--d", "32", "--width", "32", "--dd", "32"])
    W = C.World(7, 3, "chain", 3, 1, dev)
    S = 3
    actor = NC.Actor(W, S, a)
    task = NC.make_tasks(W, 6, gen, 3)
    # sys_act = the system's own act; run without changes = nocheat's greedy rollout
    val, stamp = NC.start_cells(W, S, task, a)
    st = NC.state(task, val, stamp, 1, 3)
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(sys_act(actor, st), actor.act(st)))
    with torch.no_grad():
        recs, y, succ = run(W, S, actor, task, 3, no_force(6, W.N, dev), a)
        nrecs, nsucc, _, _ = NC.rollout(W, S, actor, task, 3, a, gen, greedy=True)
    assert all(torch.equal(r["v"], q["v"]) and torch.equal(r["c"], q["c"]) for r, q in zip(recs, nrecs))
    assert torch.equal(succ, nsucc)
    # changes commute: the result depends on the set of forced decisions only
    f0 = no_force(6, W.N, dev)
    ta, tya, cha = torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long), torch.full((6,), 3)
    tb, tyb, chb = torch.ones(6, dtype=torch.long), torch.full((6,), 2), torch.full((6,), 2)
    fab = apply_change(apply_change(f0, ta, tya, cha), tb, tyb, chb)
    fba = apply_change(apply_change(f0, tb, tyb, chb), ta, tya, cha)
    with torch.no_grad():
        ra, ya, _ = run(W, S, actor, task, 3, fab, a)
        rb, yb, _ = run(W, S, actor, task, 3, fba, a)
    assert all(torch.equal(p["v"], q["v"]) for p, q in zip(ra, rb)) and torch.equal(ya, yb)
    assert (ra[0]["v"] == 3).all() and (ra[1]["c"] == 2).all()
    # a forced last value: y = 1 if right, 0 if not
    fl = apply_change(f0, torch.full((6,), 2), torch.zeros(6, dtype=torch.long), task["truth"][:, 2])
    with torch.no_grad():
        _, yl, sl = run(W, S, actor, task, 3, fl, a)
    assert (yl.abs() < 1e-6).all() and sl.all()                    # a forced right final value: error 0
    # straight-through replay: the same forward; a loss at step 1 reaches step 0's expert output; without it, not
    rr, yr, _ = run(W, S, actor, task, 3, f0, a, st_grad=True)
    assert all(torch.equal(p["v"], q["v"]) for p, q in zip(rr, recs)) and torch.allclose(yr, y, atol=1e-5)
    g = torch.autograd.grad(F.cross_entropy(rr[1]["lg"], task["truth"][:, 1]), rr[0]["lg"])[0]
    assert g.abs().sum() > 0
    rn, _, _ = run(W, S, actor, task, 3, f0, a)
    g0 = torch.autograd.grad(F.cross_entropy(rn[1]["lg"], task["truth"][:, 1]), rn[0]["lg"], allow_unused=True)[0]
    assert g0 is None or g0.abs().sum() == 0                       # hard cells: step 1 does not see step 0's output
    print("check: sys_act = the system's act; a run without changes = the greedy rollout; changes commute; a forced "
          "right final value gives error 0; the straight-through replay has the same forward and passes the error back")
    # the Dreamer's pieces: masks, decode, encode/dynamics shapes, imagination and world-model losses
    dr = Dreamer(W, S, a)
    cont = contents(W, S, a, recs, f0, 3)
    z = dr.encode(task, cont)
    assert z.shape == (6, 1 + W.n_in + 2 * W.N, 32)
    m = change_mask(dr, 3, cont["fl"], cont["e"], cont["c"], cont["v"])
    assert m.shape == (6, W.N * dr.A) and int(m[0].sum()) == 3 * ((W.P - 1) + (a.experts - 1) + (S - 1))
    t, j, ty, ch = decode(dr, torch.tensor([0, dr.A + W.P, 2 * dr.A + W.P + a.experts + 1]))
    assert t.tolist() == [0, 1, 2] and ty.tolist() == [0, 1, 2] and ch.tolist() == [0, 0, 1]
    assert dr.dynamics(z, t[:1].expand(6), j[:1].expand(6)).shape == z.shape
    print("check: change masks and decoding; encoder and dynamics shapes")
    log = Log(None)
    for extra in (["--teach", "prev"], ["--teach", "all", "--end", "0.1"], ["--teach", "prev", "--end", "0.1"],
                  ["--teach", "all"], ["--proposer", "random"], ["--program", "tree", "--teach", "all"],
                  ["--start", "acc", "--teach", "prev"], ["--proposer", "none", "--end", "1.0"]):
        aa = parse(["--updates", "4", "--batch", "16", "--test", "32", "--eval_every", "2", "--log_every", "1", "--prefill", "2",
                    "--nodes", "3", "--S", "3", "--d", "32", "--width", "32", "--dd", "32", "--curr_success", "0.0"]
                   + extra)
        Wx = C.World(aa.P, aa.ops, aa.program, aa.nodes, 1, dev)
        learn(aa, Wx, log, dev, torch.Generator().manual_seed(1))
        print(f"check: {' '.join(extra)} ran")
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/dreamer")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--P", type=int, default=7)
    p.add_argument("--ops", type=int, default=3)
    p.add_argument("--program", choices=["chain", "tree"], default="chain")
    p.add_argument("--nodes", type=int, default=3)
    p.add_argument("--S", type=int, default=3)
    # the system (as nocheat.py)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--start", choices=["x", "acc"], default="x")
    p.add_argument("--lr", type=float, default=1e-3)
    # how the system learns from the Dreamer
    p.add_argument("--teach", choices=["prev", "all"], default="prev",
                   help="a confirmed value change teaches only its expert (prev) or all earlier steps (all)")
    p.add_argument("--end", type=float, default=0.0, help="weight of the ordinary end error (0: none)")
    p.add_argument("--proposer", choices=["dreamer", "random", "none"], default="dreamer")
    # the Dreamer
    p.add_argument("--K", type=int, default=3, help="changes (real passes) per trajectory")
    p.add_argument("--dd", type=int, default=128)
    p.add_argument("--dl", type=int, default=2)
    p.add_argument("--d_lr", type=float, default=3e-4)
    p.add_argument("--wm_steps", type=int, default=2)
    p.add_argument("--buffer", type=int, default=48, help="recent real recomputations (batches x passes) kept")
    p.add_argument("--eps", type=float, default=0.1, help="share of uniform changes in the real passes")
    p.add_argument("--prefill", type=int, default=300, help="first updates with random changes (Dreamer's prefill)")
    p.add_argument("--ent", type=float, default=0.01)
    # schedule
    p.add_argument("--curriculum", type=int, default=1)
    p.add_argument("--curr_success", type=float, default=0.8)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--test", type=int, default=1024)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=50)
    # nocheat.Actor's settings that stay at the defaults of the system
    p.add_argument("--act_rem", type=int, default=0)
    p.add_argument("--act_flags", type=int, default=0)
    p.add_argument("--act_ops", default="read")
    p.add_argument("--n_ens", type=int, default=1)
    p.add_argument("--v_clock", type=int, default=0)
    p.add_argument("--v_private", type=int, default=0)
    p.add_argument("--v_share_grad", type=float, default=0.0)
    p.add_argument("--eps_r", type=float, default=0.0)      # nocheat.rollout's names (the comparison in --check)
    p.add_argument("--eps_v", type=float, default=0.0)
    p.add_argument("--eps_w", type=float, default=0.0)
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
    if not args.name:
        args.name = f"dr_{args.program}{args.nodes}_S{args.S}_{args.teach}_end{args.end}_{args.proposer}_s{args.seed}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    W = C.World(args.P, args.ops, args.program, args.nodes, 1, dev)
    if args.start == "acc" and W.program != "chain":
        raise SystemExit("--start acc is for chains")
    if args.proposer == "none" and args.end <= 0:
        raise SystemExit("--proposer none learns only by the end error: give --end > 0")
    res = learn(args, W, log, dev, gen)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": res}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
