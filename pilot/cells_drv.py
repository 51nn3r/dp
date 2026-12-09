"""Experiment 28 (2026-12-04): drivers (DBM's term: an external program the model works with) as experts of the cell
system. Here: a SAT solver. Its answer is mixed into the cells like any expert's output; the question it gets is made
of discrete choices, so no gradient reaches them.

Tasks (7 tokens per row, every token a cell; rows get random ids per puzzle):
  cnf    one CNF formula with exactly one solution: a FORM row, a DECL row per variable (NAME DECL ...), a CL row per
         clause (CL POL NAME POL NAME POL NAME, POL in POS / NEG / NONE); answer: every variable's value, read at the
         NAME cell of its DECL row. Asking the solver = copying the clauses
  multi  G formulas (each: FORM row, DECL rows, CL rows; satisfiable or not, about half each) and an ASK row; answer:
         how many formulas are satisfiable, read at the ASK cell. Several questions, then a conclusion
  kk     knights and knaves (cells_kk.py's statements as rows) after a FORM row; answer: every speaker, read at the
         speaker's NAME cell. Asking the solver = translating each statement into clauses
Entity cells (what the solver's variables can be): the NAME cells of DECL rows / of speakers. Header cells: FORM cells.

System: cells h = embedded text; K steps (K drawn per batch in kmin..kmax); a step mixes the experts per cell,
h <- h + w_tf * (layer(h) - h) + w_sat * d_sat, with w = softmax(router(h)).
SAT driver:
  question  every cell may ask one clause: emit or not; group = pointer to a header cell (clauses of one group form
            one formula); 3 literals, each NONE / POS / NEG and a pointer to an entity cell. Read by a small reader (a
            norm and linear heads on the cells, detached: the reader learns only by its own credit). Format errors are
            impossible by construction (typed fields); what can be wrong: an empty clause, too many variables (> --cap);
            at first a cell asks with chance about 0.05
  solving   every assignment of the group's variables (its pointed entity cells), exactly
  answer    learned vectors added at the cells: at a variable, its value in the first solution (true / false) and
            whether all solutions agree on it (fixed / free); at a header, the status (one solution / several / none /
            too many variables); nothing where the solver was not asked
Reader credit (--credit):
  dreamer    after the backward pass, minus the gradient of the loss at the driver's output is its wanted change; M
             questions sampled from the reader are run through the solver; the reader learns towards the best one if
             its first-order predicted loss change is below that of the question used (else nothing): a question the
             solver cannot use only loses to usable ones, never to not asking
  reinforce  REINFORCE with the puzzle's loss as negative reward, batch-mean baseline
  oracle     the true clauses (the copy / the translation; kk: Tseitin clauses of "x iff statement") are asked; checks
             that the rest can read and use the solver's answer
--driver off: the same system without the driver (one expert). Everything except the reader learns by gradient descent.
Logged at test: accuracy; the same with the driver's output removed (how much the system relies on it); the share of
puzzles where the solver's answer (argmax question) equals its answer to the true clauses; the router's weight on
the driver at the entity cells; the share of cells asking; the statuses.
  python3 cells_drv.py --task cnf --credit oracle
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import cells_kk as KK

PAD, SAYS, IS, NOT, AND, OR, IMP, IFF, KNIGHT, KNAVE, DECL, CL, POS, NEG, NONE, FORM, ASK = range(17)
NAME0, N_NAMES, ROW, N_IDS = 17, 16, 7, 96
V = NAME0 + N_NAMES
GMAX = 4


def assignments(n, device="cpu"):
    return ((torch.arange(2 ** n, device=device)[:, None] >> torch.arange(n, device=device)[None]) & 1).bool()


def rand_clause(C, n, gen):
    """One random clause per puzzle: 2 or 3 different variables (1..2 if n < 3), random signs; (C, 3) each."""
    k = min(3, n)
    var = torch.zeros(C, 3, dtype=torch.long)
    var[:, :k] = torch.rand(C, n, generator=gen).argsort(1)[:, :k]
    sign = torch.randint(0, 2, (C, 3), generator=gen).bool()
    used = torch.zeros(C, 3, dtype=torch.bool)
    used[:, :max(1, k - 1)] = True
    if k >= 2:
        used[:, k - 1] = torch.rand(C, generator=gen) < 0.5
    return var, sign, used


def clause_value(X, var, sign, used):
    """(C, A): the clause under every assignment X (A, n)."""
    return ((X.T[var] == sign[..., None]) & used[..., None]).any(1)


def formulas(C, n, gen, mode, cap_cl, m=None):
    """mode 'unique': clauses true under a random s until s is the only solution; 'unsat': random clauses until none
    is left; 'sat': m clauses true under a random s. Only clauses that remove an assignment are kept (not for 'sat').
    Returns var, sign, used (C, L, 3), clause count (C,), done (C,), s (C, n)."""
    X = assignments(n)
    s = torch.randint(0, 2, (C, n), generator=gen).bool()
    alive = torch.ones(C, 2 ** n, dtype=torch.bool)
    vs, ss, us = [], [], []
    count = torch.zeros(C, dtype=torch.long)
    steps = cap_cl if m is None else int(m.max())
    for i in range(steps):
        var, sign, used = rand_clause(C, n, gen)
        if mode in ("unique", "sat"):                         # make the clause true under s
            fix = ~((s.gather(1, var) == sign) & used).any(1)
            sign[:, 0] = torch.where(fix, s.gather(1, var[:, :1]).squeeze(1), sign[:, 0])
        new = alive & clause_value(X, var, sign, used)
        if mode == "sat":
            keep = i < m
        else:
            keep = (new.sum(1) < alive.sum(1))
            alive = torch.where(keep[:, None], new, alive)
        vs.append(var), ss.append(sign), us.append(used & keep[:, None])
        count += keep.long()
        if mode == "unique" and bool((alive.sum(1) == 1).all()) or mode == "unsat" and bool((alive.sum(1) == 0).all()):
            break
    var, sign, used = torch.stack(vs, 1), torch.stack(ss, 1), torch.stack(us, 1)
    order = (~used.any(-1)).long().argsort(dim=1, stable=True)     # kept clauses first
    var, sign, used = (t.gather(1, order[..., None].expand(-1, -1, 3)) for t in (var, sign, used))
    done = {"unique": alive.sum(1) == 1, "unsat": alive.sum(1) == 0, "sat": torch.ones(C, dtype=torch.bool)}[mode]
    return var, sign, used, count, done, s


def layout(blocks, ask, gen):
    """blocks: list over formulas of (names (B, n), var, sign, used (B, L, 3)) -> tokens, row ids, entity / header
    cell positions, oracle question (clause of row r asked at its first cell)."""
    B = blocks[0][0].shape[0]
    rows, ent, head, oq = [], [], [], []
    for g, (names, var, sign, used) in enumerate(blocks):
        n, L = names.shape[1], var.shape[1]
        head.append(torch.full((B,), len(rows) * ROW))
        rows.append(torch.tensor([FORM] + [PAD] * 6).expand(B, ROW))
        base = len(ent)
        for i in range(n):
            ent.append(torch.full((B,), len(rows) * ROW))
            rows.append(torch.stack([names[:, i], torch.full((B,), DECL)] + [torch.full((B,), PAD)] * 5, 1))
        for c in range(L):
            u = used[:, c]
            pol = torch.where(u, torch.where(sign[:, c], POS, NEG), NONE)
            nm = torch.where(u, names.gather(1, var[:, c]), PAD)
            row = torch.stack([torch.full((B,), CL), pol[:, 0], nm[:, 0], pol[:, 1], nm[:, 1], pol[:, 2], nm[:, 2]], 1)
            row = torch.where(u.any(1, keepdim=True), row, PAD)
            oq.append((len(rows) * ROW, g, u, sign[:, c], var[:, c] + base))
            rows.append(row)
    if ask:
        rows.append(torch.tensor([ASK] + [PAD] * 6).expand(B, ROW))
    tok = torch.cat(rows, 1)
    R = len(rows)
    rid = torch.rand(B, N_IDS, generator=gen).argsort(1)[:, :R].repeat_interleave(ROW, 1)
    T = tok.shape[1]
    q = {"emit": torch.zeros(B, T, dtype=torch.long), "grp": torch.zeros(B, T, dtype=torch.long),
         "pol": torch.zeros(B, T, 3, dtype=torch.long), "var": torch.zeros(B, T, 3, dtype=torch.long)}
    for cell, g, u, sg, vr in oq:
        q["emit"][:, cell] = u.any(1).long()
        q["grp"][:, cell] = g
        q["pol"][:, cell] = torch.where(u, torch.where(sg, 1, 2), 0)
        q["var"][:, cell] = torch.where(u, vr, 0)
    ctx = {"tok": tok, "rid": rid, "ent": torch.stack(ent, 1), "head": torch.stack(head, 1), "oq": q}
    ctx["ent_mask"] = torch.ones_like(ctx["ent"], dtype=torch.bool)
    ctx["head_mask"] = torch.ones_like(ctx["head"], dtype=torch.bool)
    ctx["ask"] = torch.full((B,), (R - 1) * ROW)
    return ctx


def pad_rows(t, L):
    out = torch.zeros(t.shape[0], L, *t.shape[2:], dtype=t.dtype)
    m = min(L, t.shape[1])
    out[:, :m] = t[:, :m]
    return out


def task_cnf(B, n, gen):
    out, have = [], 0
    while have < B:
        var, sign, used, count, done, s = formulas(B - have + 16, n, gen, "unique", 8 * n)
        k = done.nonzero().squeeze(1)[: B - have]
        out.append((var[k], sign[k], used[k], count[k], s[k]))
        have += len(k)
    L = max(int(o[3].max()) for o in out)
    var, sign, used = (torch.cat([pad_rows(o[i], L) for o in out]) for i in range(3))
    s = torch.cat([o[4] for o in out])
    names = torch.rand(B, N_NAMES, generator=gen).argsort(1)[:, :n] + NAME0
    ctx = layout([(names, var, sign, used)], False, gen)
    ctx["ans"], ctx["kind"] = s.float(), "assign"
    return ctx


def task_multi(B, G, gen, n=None):
    n = n or int(torch.randint(3, 5, (1,), generator=gen))
    names = torch.rand(B, N_NAMES, generator=gen).argsort(1)[:, :G * n] + NAME0
    blocks, nsat, L = [], torch.zeros(B, dtype=torch.long), 3 * n
    for g in range(G):
        parts, have = [], 0
        while have < B:                                       # unsatisfiable formulas with at most L clauses
            var, sign, used, count, done, _ = formulas(B - have + 32, n, gen, "unsat", L)
            k = (done & (count <= L)).nonzero().squeeze(1)[: B - have]
            parts.append((var[k, :L], sign[k, :L], used[k, :L], count[k]))
            have += len(k)
        var, sign, used = (torch.cat([pad_rows(p[i], L) for p in parts]) for i in range(3))
        count = torch.cat([p[3] for p in parts])
        sat = torch.rand(B, generator=gen) < 0.5                # the same number of clauses, true under some s
        v2, s2, u2, _, _, _ = formulas(B, n, gen, "sat", L, m=count)
        v2, s2, u2 = (pad_rows(t, L) for t in (v2, s2, u2))
        var, sign, used = (torch.where(sat[:, None, None], b, a) for a, b in ((var, v2), (sign, s2), (used, u2)))
        nsat += sat.long()
        blocks.append((names[:, g * n:(g + 1) * n], var, sign, used))
    ctx = layout(blocks, True, gen)
    ctx["ans"], ctx["kind"] = nsat, "count"
    return ctx


def task_kk(B, N, gen):
    tok, _, ans = KK.puzzles(B, N, gen)
    tok = torch.where(tok >= KK.NAME0, tok - KK.NAME0 + NAME0, tok).view(B, N, ROW)
    rows = torch.cat([torch.tensor([FORM] + [PAD] * 6).expand(B, 1, ROW), tok], 1)
    R = N + 1
    T = R * ROW
    rid = torch.rand(B, N_IDS, generator=gen).argsort(1)[:, :R].repeat_interleave(ROW, 1)
    ctx = {"tok": rows.reshape(B, T), "rid": rid, "ent": (torch.arange(N) + 1)[None].expand(B, N) * ROW,
           "head": torch.zeros(B, 1, dtype=torch.long), "ask": torch.zeros(B, dtype=torch.long)}
    ctx["ent_mask"] = torch.ones(B, N, dtype=torch.bool)
    ctx["head_mask"] = torch.ones(B, 1, dtype=torch.bool)
    ctx["ans"], ctx["kind"] = ans, "assign"
    # oracle: Tseitin clauses of "x iff op(la, lb)", clause j asked at cell j of the speaker's row
    nm = tok[..., 0]
    op, pa, a_nm, pb, b_nm = tok[..., 2], tok[..., 3] == KNIGHT, tok[..., 4], tok[..., 5] == KNIGHT, tok[..., 6]
    a = (a_nm[..., None] == nm[:, None, :]).float().argmax(-1)
    b = (b_nm[..., None] == nm[:, None, :]).float().argmax(-1)
    x = torch.arange(N)[None].expand(B, N)
    X, A, Bl = (x, True), (a, pa), (b, pb)
    neg = lambda l: (l[0], ~l[1] if torch.is_tensor(l[1]) else not l[1])
    table = {IS: [[neg(X), A], [X, neg(A)]], NOT: [[neg(X), neg(A)], [X, A]],
             AND: [[neg(X), A], [neg(X), Bl], [X, neg(A), neg(Bl)]], OR: [[neg(X), A, Bl], [X, neg(A)], [X, neg(Bl)]],
             IMP: [[neg(X), neg(A), Bl], [X, A], [X, neg(Bl)]],
             IFF: [[neg(X), neg(A), Bl], [neg(X), A, neg(Bl)], [X, A, Bl], [X, neg(A), neg(Bl)]]}
    q = {"emit": torch.zeros(B, T, dtype=torch.long), "grp": torch.zeros(B, T, dtype=torch.long),
         "pol": torch.zeros(B, T, 3, dtype=torch.long), "var": torch.zeros(B, T, 3, dtype=torch.long)}
    for o, cls in table.items():
        m = op == o                                                   # (B, N)
        for j, lits in enumerate(cls):
            cell = (x + 1) * ROW + j
            for li, (v, s) in enumerate(lits):
                s = torch.full((B, N), s, dtype=torch.bool) if not torch.is_tensor(s) else s
                for qq, val in (("pol", torch.where(s, 1, 2)), ("var", v)):
                    cur = q[qq].view(B, T, 3)[:, :, li].gather(1, cell)
                    q[qq][:, :, li].scatter_(1, cell, torch.where(m, val, cur))
            q["emit"].scatter_(1, cell, torch.where(m, 1, q["emit"].gather(1, cell)))
    ctx["oq"] = q
    return ctx


def make(task, B, size, gen):
    return {"cnf": task_cnf, "multi": task_multi, "kk": task_kk}[task](B, size, gen)


@torch.no_grad()
def solve(q, ctx, cap):
    """The solver: per group, every assignment of its variables. Codes: value 0 none / 1 true / 2 false, agreement
    0 none / 1 fixed / 2 free (at entity cells), status 0 not asked / 1 one solution / 2 several / 3 none / 4 too many
    variables (at header cells); (B, T) each, and the status per header (B, H)."""
    emit, grp, pol, var = q["emit"].bool(), q["grp"], q["pol"], q["var"]
    B, T = emit.shape
    H, NE = ctx["head"].shape[1], ctx["ent"].shape[1]
    dev = emit.device
    used = (pol > 0) & emit[..., None]
    idx = grp[..., None] * NE + var
    pointed = torch.zeros(B, H * NE, device=dev).scatter_add_(1, idx.flatten(1), used.flatten(1).float()).view(B, H, NE) > 0
    count = pointed.sum(-1)
    slot = pointed.long().cumsum(-1) - 1
    has = torch.zeros(B, H, device=dev).scatter_add_(1, grp, emit.float()) > 0
    n = max(1, min(cap, int(count.max())))
    X = assignments(n, dev)
    lslot = slot.view(B, H * NE).gather(1, idx.flatten(1)).view(B, T, 3).clamp(0, n - 1)
    viol = torch.zeros(B, H, X.shape[0], device=dev)
    chunk = max(1, int(2e7 // (T * 3 * X.shape[0])))
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        lit = X.T[lslot[sl]] == (pol[sl] == 1)[..., None]
        bad = (emit[sl][..., None] & ~(lit & used[sl][..., None]).any(2)).float()
        viol[sl] = torch.einsum("bth,bta->bha", F.one_hot(grp[sl], H).float(), bad)
    beyond = (torch.arange(n, device=dev)[None, None] >= count[..., None]).float()
    sol = (viol == 0) & (torch.einsum("an,bhn->bha", X.float(), beyond) == 0)
    ns = sol.sum(-1)
    err = count > cap
    stat = torch.where(~has, 0, torch.where(err, 4, torch.where(ns == 0, 3, torch.where(ns == 1, 1, 2))))
    bits = X[sol.float().argmax(-1)]                                       # (B, H, n): the first solution
    any_t = torch.einsum("bha,an->bhn", sol.float(), X.float()) > 0
    any_f = torch.einsum("bha,an->bhn", sol.float(), (~X).float()) > 0
    cand = pointed & ((stat == 1) | (stat == 2))[..., None]
    hs = cand.float().argmax(1)                                            # (B, NE): the first group using it
    have = cand.any(1) & ctx["ent_mask"]
    s_e = slot.gather(1, hs[:, None]).squeeze(1).clamp(0, n - 1)
    pick = lambda t: t.reshape(B, H * n).gather(1, hs * n + s_e)
    v_e, free_e = pick(bits), pick(any_t) & pick(any_f)
    val = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
    fr = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
    st = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
    ent = torch.where(ctx["ent_mask"], ctx["ent"], T)
    val.scatter_(1, ent, torch.where(have, torch.where(v_e, 1, 2), 0))
    fr.scatter_(1, ent, torch.where(have, torch.where(free_e, 2, 1), 0))
    st.scatter_(1, torch.where(ctx["head_mask"], ctx["head"], T), stat)
    return val[:, :T], fr[:, :T], st[:, :T], stat


class Reader(nn.Module):
    """The driver's own small net: reads the (detached) cells (--rlayer 1: through its own attention layer, so a cell's
    question can use any cells) and gives the question's logits."""

    def __init__(self, d, heads=4, rlayer=0):
        super().__init__()
        self.d = d
        self.body = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True) \
            if rlayer else None
        self.norm = nn.LayerNorm(d)
        self.emit, self.pol = nn.Linear(d, 2), nn.Linear(d, 9)
        self.gq, self.gk, self.vq, self.vk = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        with torch.no_grad():                                   # at first a cell asks with chance about 0.05 (random
            self.emit.bias.copy_(torch.tensor([0.0, -3.0]))    # clauses in half the cells contradict each other)

    def forward(self, h, ctx):
        B, T, d = h.shape
        x = self.norm(self.body(h) if self.body is not None else h)
        xp = torch.cat([x, torch.zeros(B, 1, d, device=h.device)], 1)
        at = lambda pos, m: xp.gather(1, torch.where(m, pos, T)[..., None].expand(-1, -1, d))
        hd, en = at(ctx["head"], ctx["head_mask"]), at(ctx["ent"], ctx["ent_mask"])
        grp = torch.einsum("btd,bhd->bth", self.gq(x), self.gk(hd)) / math.sqrt(d)
        var = torch.einsum("btld,bed->btle", self.vq(x).view(B, T, 3, d), self.vk(en)) / math.sqrt(d)
        return {"emit": self.emit(x), "grp": grp.masked_fill(~ctx["head_mask"][:, None], -1e9),
                "pol": self.pol(x).view(B, T, 3, 3), "var": var.masked_fill(~ctx["ent_mask"][:, None, None], -1e9)}


def sample(lg, greedy=False):
    return {k: (v.argmax(-1) if greedy else torch.distributions.Categorical(logits=v.float()).sample())
            for k, v in lg.items()}


def logp_cells(lg, q):
    """Per cell: log-probability of its part of question q (fields that do not matter are left out)."""
    lp = {k: torch.log_softmax(v.float(), -1).gather(-1, q[k][..., None]).squeeze(-1) for k, v in lg.items()}
    e = q["emit"].float()
    return lp["emit"] + e * lp["grp"] + e * (lp["pol"] + (q["pol"] > 0).float() * lp["var"]).sum(-1)


def logp(lg, q):
    return logp_cells(lg, q).sum(1)


class Net(nn.Module):
    def __init__(self, d, heads, driver, rlayer=0):
        super().__init__()
        self.tok, self.pos, self.rid = nn.Embedding(V, d), nn.Embedding(ROW, d), nn.Embedding(N_IDS, d)
        self.blk = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.driver = driver
        if driver:
            self.router, self.reader = nn.Linear(d, 2), Reader(d, heads, rlayer)
            self.e_val, self.e_free = nn.Embedding(3, d, padding_idx=0), nn.Embedding(3, d, padding_idx=0)
            self.e_stat = nn.Embedding(5, d, padding_idx=0)
        self.norm, self.out_a, self.out_c = nn.LayerNorm(d), nn.Linear(d, 1), nn.Linear(d, GMAX + 1)

    def embed(self, ctx):
        T = ctx["tok"].shape[1]
        return self.tok(ctx["tok"]) + self.pos(torch.arange(T, device=ctx["tok"].device) % ROW)[None] + \
            self.rid(ctx["rid"])

    def answer(self, h, ctx):
        if ctx["kind"] == "count":
            return self.out_c(self.norm(h.gather(1, ctx["ask"][:, None, None].expand(-1, 1, h.shape[2])).squeeze(1)))
        return self.out_a(self.norm(h.gather(1, ctx["ent"][..., None].expand(-1, -1, h.shape[2])))).squeeze(-1)


def run(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device(a.device)
    net = Net(a.d, a.heads, a.driver == "sat", a.rlayer).to(dev)
    reader_params = list(net.reader.parameters()) if net.driver else []
    other = [p for n_, p in net.named_parameters() if not n_.startswith("reader.")]
    groups = [{"params": other}] + ([{"params": reader_params, "lr": a.rlr}] if reader_params else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.updates))))
    to = lambda ctx: {k: ({kk: vv.to(dev) for kk, vv in v.items()} if isinstance(v, dict) else
                          v.to(dev) if torch.is_tensor(v) else v) for k, v in ctx.items()}

    def forward(ctx, k, mode, keep=False, nodrv=False):
        """mode: train (sampled questions), test (argmax) ; returns answer logits and the per-step trace."""
        h, trace = net.embed(ctx), []
        for _ in range(k):
            d_tf = net.blk(h) - h
            if not net.driver:
                h = h + d_tf
                continue
            w = torch.softmax(net.router(h), -1)
            lg = net.reader(h.detach(), ctx)
            if a.credit == "oracle":
                q = ctx["oq"]
            else:
                q = sample(lg, greedy=mode == "test")
            val, fr, st, stat = solve(q, ctx, a.cap)
            d_s = net.e_val(val) + net.e_free(fr) + net.e_stat(st)
            if nodrv:
                d_s = torch.zeros_like(d_s)
            if keep:
                d_s.retain_grad()
            h = h + w[..., :1] * d_tf + w[..., 1:] * d_s
            if keep:
                h.retain_grad()
            trace.append({"lg": lg, "q": q, "d_s": d_s, "w": w, "stat": stat, "codes": (val, fr, st), "h": h})
        return net.answer(h, ctx), trace

    def puzzle_loss(out, ctx):
        if ctx["kind"] == "count":
            return F.cross_entropy(out, ctx["ans"], reduction="none")
        return (F.binary_cross_entropy_with_logits(out, ctx["ans"], reduction="none") * ctx["ent_mask"]).sum(1) / \
            ctx["ent_mask"].sum(1)

    def right(out, ctx):
        if ctx["kind"] == "count":
            return out.argmax(-1) == ctx["ans"]
        return ((out > 0) == (ctx["ans"] > 0.5)).all(1)

    egen = torch.Generator().manual_seed(12345)
    tests = {s: make(a.task, a.n_test, s, egen) for s in a.test_sizes}

    def evaluate():
        net.eval()
        res = {}
        with torch.no_grad():
            for s, ctx_cpu in tests.items():
                agg = {"acc": 0.0, "acc_nodrv": 0.0, "drv_right": 0.0, "w_drv": 0.0, "ask": 0.0, "stat": [0.0] * 5}
                nb = 0
                for i in range(0, a.n_test, a.eval_batch):
                    ctx = to({k: (v[i:i + a.eval_batch] if torch.is_tensor(v) else
                                  {kk: vv[i:i + a.eval_batch] for kk, vv in v.items()} if isinstance(v, dict) else v)
                              for k, v in ctx_cpu.items()})
                    out, tr = forward(ctx, a.kmax, "test")
                    agg["acc"] += float(right(out, ctx).float().sum())
                    if net.driver:
                        out0, _ = forward(ctx, a.kmax, "test", nodrv=True)
                        agg["acc_nodrv"] += float(right(out0, ctx).float().sum())
                        last = tr[-1]
                        ov, of, os_, _ = solve(ctx["oq"], ctx, a.cap)
                        mv, mf, ms = last["codes"]
                        agg["drv_right"] += float(((mv == ov) & (ms == os_)).all(1).float().sum())
                        agg["w_drv"] += float(last["w"][..., 1].gather(1, ctx["ent"]).mean(1).sum())
                        agg["ask"] += float(last["q"]["emit"].float().mean(1).sum())
                        for c in range(5):
                            agg["stat"][c] += float((last["stat"] == c).float().mean(1).sum())
                    nb += out.shape[0]
                r = {k: (round(v / nb, 3) if not isinstance(v, list) else [round(x / nb, 3) for x in v])
                     for k, v in agg.items()}
                if not net.driver:
                    r = {"acc": r["acc"]}
                res[s] = r
        net.train()
        return res

    t0, curve = time.time(), []
    for step in range(1, a.updates + 1):
        size = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen))
        ctx = to(make(a.task, a.batch, size, gen))
        k = int(torch.randint(a.kmin, a.kmax + 1, (1,), generator=gen))
        keep = net.driver and a.credit == "dreamer"
        out, trace = forward(ctx, k, "train", keep=keep)
        lb = puzzle_loss(out, ctx)
        loss = lb.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if net.driver and a.credit in ("dreamer", "reinforce"):
            rl = 0.0
            for tr in trace:
                if a.credit == "reinforce":
                    rl = rl + ((lb.detach() - lb.detach().mean()) * logp(tr["lg"], tr["q"])).mean()
                    continue
                # minus the wanted change of the cells after this step (not scaled by the router's weight: the
                # driver's answer is judged by what it would do if used)
                G = (tr["h"].grad if a.wanted == "cells" else tr["d_s"].grad)
                if G is None:
                    continue
                lgd = {kk: vv.detach() for kk, vv in tr["lg"].items()}
                q0, d0 = tr["q"], tr["d_s"].detach()
                B_, T_ = q0["emit"].shape
                with torch.no_grad():
                    ov = solve(ctx["oq"], ctx, a.cap)
                    agree = lambda c: ((c[0] == ov[0]) & (c[2] == ov[2])).float().mean(1)
                    inv_v = torch.where(ov[0] == 1, 2, torch.where(ov[0] == 2, 1, 0))     # true <-> false
                    agree_i = lambda c: ((c[0] == inv_v) & (ov[0] > 0)).float().sum(1)
                    a0, a0i = agree(tr["codes"]), agree_i(tr["codes"])
                won_n, up, down, upi, downi = 0.0, 0.0, 0.0, 0.0, 0.0
                tgt = {kk: vv.clone() for kk, vv in q0.items()}         # accepted alternatives, per cell
                wgt = torch.zeros(B_, T_, device=dev)
                best = torch.zeros(B_, device=dev)                      # --accept best: the lowest score so far
                with torch.no_grad():
                    for _ in range(a.M):
                        qm = sample(lgd)
                        if a.cand == "row":                         # resample one random row of the question
                            r = torch.randint(0, T_ // ROW, (B_,), device=dev)
                            mask = (torch.arange(T_, device=dev)[None] // ROW) == r[:, None]
                        else:
                            mask = torch.ones(B_, T_, dtype=torch.bool, device=dev)
                        qn = {kk: torch.where(mask.view(B_, T_, *[1] * (vv.dim() - 2)), qm[kk], q0[kk])
                              for kk, vv in q0.items()}
                        codes = solve(qn, ctx, a.cap)
                        dm = net.e_val(codes[0]) + net.e_free(codes[1]) + net.e_stat(codes[2])
                        sc = (G * (dm - d0)).sum((1, 2))
                        better = sc < (best if a.accept == "best" else 0)
                        best = torch.where(better, sc, best)
                        da = agree(codes) - a0
                        up += float((better & (da > 0)).sum())
                        down += float((better & (da < 0)).sum())
                        dai = agree_i(codes) - a0i
                        upi += float((better & (dai > 0)).sum())
                        downi += float((better & (dai < 0)).sum())
                        won_n += float(better.sum())
                        take = mask & better[:, None]
                        if a.accept == "best":                      # only the best alternative of the puzzle
                            wgt = torch.where(better[:, None], torch.zeros_like(wgt), wgt)
                            for kk in tgt:
                                tgt[kk] = torch.where(better.view(B_, *[1] * (tgt[kk].dim() - 1)), q0[kk], tgt[kk])
                        for kk in tgt:
                            tgt[kk] = torch.where(take.view(B_, T_, *[1] * (tgt[kk].dim() - 2)), qn[kk], tgt[kk])
                        wgt += take.float()
                rl = rl - ((wgt > 0).float() * logp_cells(tr["lg"], tgt)).sum() / B_
                diag["won"] = round(won_n / (B_ * a.M), 3)
                diag["won_closer"] = round(up / max(won_n, 1), 3)
                diag["won_farther"] = round(down / max(won_n, 1), 3)
                diag["won_closer_inverted"] = round(upi / max(won_n, 1), 3)      # to the truth with true / false
                diag["won_farther_inverted"] = round(downi / max(won_n, 1), 3)   # swapped (a sign the net may use)
            if torch.is_tensor(rl):
                rl.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.every == 0 or step == a.updates:
            curve.append((step, evaluate()))
            print(time.strftime("%H:%M:%S"), f"step {step}/{a.updates} loss {float(loss):.4f} {diag} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            for s, r in curve[-1][1].items():
                print(f"   size {s}: {r}", flush=True)
    mem = round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else None
    return {"params": sum(p.numel() for n_, p in net.named_parameters() if not n_.startswith("reader.")),
            "reader_params": sum(p.numel() for p in reader_params), "final": curve[-1][1], "curve": curve,
            "peak_mem_mb": mem, "seconds": round(time.time() - t0, 1), "config": vars(a)}


diag = {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="cnf", choices=["cnf", "multi", "kk"])
    ap.add_argument("--driver", default="sat", choices=["sat", "off"])
    ap.add_argument("--credit", default="dreamer", choices=["dreamer", "reinforce", "oracle"])
    ap.add_argument("--M", type=int, default=8, help="dreamer: questions sampled per step")
    ap.add_argument("--accept", default="all", choices=["all", "best"],
                    help="dreamer: learn every alternative better than the question used, or only the best one")
    ap.add_argument("--cand", default="row", choices=["row", "all"],
                    help="dreamer: a sampled alternative changes one random row of the question, or all of it")
    ap.add_argument("--wanted", default="cells", choices=["cells", "output"],
                    help="dreamer: wanted change = of the cells after the step, or of the driver's output (router-scaled)")
    ap.add_argument("--rlayer", type=int, default=1, help="the reader has its own attention layer")
    ap.add_argument("--cap", type=int, default=10, help="most variables in one formula")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--nmin", type=int, default=3, help="training sizes: variables (cnf), formulas (multi), people (kk)")
    ap.add_argument("--nmax", type=int, default=6)
    ap.add_argument("--test_sizes", type=int, nargs="+", default=[3, 4, 5, 6, 8, 10])
    ap.add_argument("--updates", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval_batch", type=int, default=250)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rlr", type=float, default=1e-3, help="the reader's learning rate")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    print("@@RESULT " + json.dumps(run(a)), flush=True)
