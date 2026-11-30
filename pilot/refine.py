"""Pilot for the thesis: a transformer encoder writes the whole answer window at once and refines it over passes.
Before every pass a gate chooses one of the experts or STOP. The reward comes only at the end: 1 if every digit is
right, minus lam times the cost of the passes. Question: which credit across the passes trains the gate best.
Hypotheses H1-H6 and the commands: NOTES.md.

Task: a + b for n-digit numbers (least significant digit first), answer window of n+1 digits. Difficulty = the
longest run of digit pairs that sum to 9: whether a carry comes out of the run is decided before it (a pair with sum
>= 10: yes, <= 8: no; planted runs get each with probability 1/2), so a local expert has to pass that fact along the
run about its attention reach per pass: a run of k needs about k + 1 passes of a radius-1 expert.
Experts: encoders with local attention (|i - j| <= radius), each rewrites every position from the digits and the
current window. Trained once (--stage experts), supervised, on windows from their own passes, corrupted ones included,
then frozen. Luck (--eps): after each pass every position becomes a random digit with probability eps.
Gate: an encoder with full attention over the digits, the window, what changed in the last pass, the pass number and
the cost so far -> experts + STOP. Policy gradient; the arms (--arm) differ only in the credit of each decision:
  terminal  R - mean R of the same task's group (GRPO-like): the same credit for every decision of the episode
  critic1   R - V(s_t), V a learned value (Monte Carlo)
  critic0   V(s_t+1) - V(s_t), last decision R - V(s_t): "after minus before"
  phi       counterfactual Shapley values with the gate itself as the baseline (Li, Lee, Bareinboim, RLC 2026):
            players = the decisions of the episode; the decisions of a coalition are drawn anew from the gate, the
            others keep their observed randomness, the experts' noise is replayed; f(z) = R - R^z; coalitions sampled
            with their proposal and antithetic pairs; credit of a decision = sum of phi from it to the end
  noop      the older Shapley game: players = the passes, a missing pass is skipped (no-op), the other observed
            actions are replayed as they were; credit as in phi
  phi_wm    phi with the counterfactual passes run by a learned world model (one network that imitates every expert,
            --stage experts trains it); passes on the observed path are taken as observed
Randomness is drawn up front (inverse CDF), so a replay with the same numbers repeats the episode exactly.

  python refine.py --check                                   CPU, about a minute: tests and a tiny run of every arm
  python refine.py --stage experts --seed 0 --out runs/refine --device cuda:0
  python refine.py --stage control --arm phi --seed 0 --lam 0.02 --eps 0.03 --out runs/refine --device cuda:0
  python refine.py --summary runs/refine                     tables over finished runs
Queue for the server: refine.sh.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MASK = 10            # window token: nothing written yet
COST_SCALE = 10.0    # the gate sees cost / COST_SCALE
BINS = [(0, 0), (1, 2), (3, 5), (6, 8), (9, 99)]   # bins of the longest sum-9 run for the per-difficulty tables
ARMS = ["terminal", "critic1", "critic0", "phi", "noop", "phi_wm"]


# ----------------------------------------------------------------------------------------------------- task
def add_digits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B, n) + (B, n) digits, least significant first -> (B, n+1)."""
    out = torch.zeros(a.shape[0], a.shape[1] + 1, dtype=torch.long, device=a.device)
    carry = torch.zeros(a.shape[0], dtype=torch.long, device=a.device)
    for i in range(a.shape[1]):
        s = a[:, i] + b[:, i] + carry
        out[:, i] = s % 10
        carry = s // 10
    out[:, -1] = carry
    return out


def carry_chain(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B,) difficulty: the longest run of digit pairs with sum 9 (a carry or its absence travels through it)."""
    s = a + b
    run = torch.zeros(a.shape[0], dtype=torch.long, device=a.device)
    best = torch.zeros_like(run)
    for i in range(a.shape[1]):
        run = torch.where(s[:, i] == 9, run + 1, torch.zeros_like(run))
        best = torch.maximum(best, run)
    return best


def make_tasks(count: int, n: int, gen: torch.Generator, device, mode: str = "mix", fixed: int = 5):
    """Random pairs; mode mix: half of them get a planted run of uniform length 0..n-1 of pairs with sum 9, after a
    pair with sum >= 10 or <= 8 (probability 1/2 each); mode fixed: every task gets a run of exactly `fixed`.
    Returns a, b padded to n+1 positions (top position 0), the answer (count, n+1) and the chain (count,)."""
    a = torch.randint(0, 10, (count, n), generator=gen, device=device)
    b = torch.randint(0, 10, (count, n), generator=gen, device=device)
    if mode == "fixed":
        planted = torch.ones(count, dtype=torch.bool, device=device)
        length = torch.full((count,), min(fixed, n - 1), dtype=torch.long, device=device)
    else:
        planted = torch.rand(count, generator=gen, device=device) < 0.5
        length = torch.randint(0, n, (count,), generator=gen, device=device)
    start = (torch.rand(count, generator=gen, device=device) * (n - length).float()).long()
    idx = torch.arange(n, device=device)[None]
    is_gen = planted[:, None] & (idx == start[:, None])
    is_prop = planted[:, None] & (idx > start[:, None]) & (idx <= (start + length)[:, None])
    is_end = planted[:, None] & (idx == (start + length + 1)[:, None])
    ga = torch.randint(1, 10, (count, n), generator=gen, device=device)
    gb = 10 - ga + (torch.rand(count, n, generator=gen, device=device) * ga.float()).long()      # sum >= 10
    ka = torch.randint(0, 9, (count, n), generator=gen, device=device)
    kb = (torch.rand(count, n, generator=gen, device=device) * (9 - ka).float()).long()           # sum <= 8
    carry = torch.rand(count, 1, generator=gen, device=device) < 0.5
    ga, gb = torch.where(carry, ga, ka), torch.where(carry, gb, kb)
    pa = torch.randint(0, 10, (count, n), generator=gen, device=device)
    a = torch.where(is_gen, ga, torch.where(is_prop, pa, a))
    b = torch.where(is_gen, gb, torch.where(is_prop, 9 - pa, b))
    b = torch.where(is_end & (a + b == 9), (b + 1) % 10, b)
    answer = add_digits(a, b)
    chain = carry_chain(a, b)
    pad = torch.zeros(count, 1, dtype=torch.long, device=device)
    return torch.cat([a, pad], 1), torch.cat([b, pad], 1), answer, chain


# ---------------------------------------------------------------------------------------------------- models
class Layer(nn.Module):
    """Pre-LN transformer layer; attention only to |i - j| <= radius (None: all), learned relative bias per head."""

    def __init__(self, d: int, heads: int, radius: int | None, length: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.rel = nn.Parameter(torch.zeros(heads, 2 * length - 1))
        idx = torch.arange(length)
        offset = idx[None, :] - idx[:, None]
        self.register_buffer("rel_idx", offset + length - 1, persistent=False)
        far = offset.abs() > radius if radius is not None else torch.zeros_like(offset, dtype=torch.bool)
        self.register_buffer("far", far, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(D // self.heads) + self.rel[:, self.rel_idx[:L, :L]]
        att = att.masked_fill(self.far[:L, :L], float("-inf")).softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


class Refiner(nn.Module):
    """Expert (or world model with idents > 0): digits + current window -> logits of every answer digit."""

    def __init__(self, length: int, d: int, layers: int, heads: int, radius: int, idents: int = 0):
        super().__init__()
        self.ea, self.eb, self.ew = nn.Embedding(10, d), nn.Embedding(10, d), nn.Embedding(11, d)
        self.pos = nn.Parameter(torch.randn(length, d) * 0.02)
        self.ident = nn.Embedding(idents, d) if idents else None
        self.layers = nn.ModuleList(Layer(d, heads, radius, length) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, 10)

    def forward(self, a, b, w, ident=None):
        x = self.ea(a) + self.eb(b) + self.ew(w) + self.pos
        if self.ident is not None:
            x = x + self.ident(ident)[:, None]
        for layer in self.layers:
            x = layer(x)
        return self.head(self.ln(x))


class Gate(nn.Module):
    """Gate (outputs = experts + STOP) or value net (outputs = 1): full attention over [CLS, positions]."""

    def __init__(self, length: int, d: int, layers: int, heads: int, outputs: int, t_max: int):
        super().__init__()
        self.ea, self.eb, self.ew = nn.Embedding(10, d), nn.Embedding(10, d), nn.Embedding(11, d)
        self.ec = nn.Embedding(2, d)
        self.et = nn.Embedding(t_max + 1, d)
        self.spent = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.randn(length + 1, d) * 0.02)
        self.layers = nn.ModuleList(Layer(d, heads, None, length + 1) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, outputs)

    def forward(self, a, b, w, changed, t, spent):
        tok = self.ea(a) + self.eb(b) + self.ew(w) + self.ec(changed.long())
        cls = self.et(t) + self.spent(spent[:, None] / COST_SCALE)
        x = torch.cat([cls[:, None], tok], 1) + self.pos
        for layer in self.layers:
            x = layer(x)
        return self.head(self.ln(x[:, 0]))


def expert_specs(args):
    """(name, layers, radius, cost) of every expert."""
    return [("small", 1, 1, args.costs[0]), ("big", 2, 3, args.costs[1])]


def build_experts(args, length: int, device):
    experts = [Refiner(length, args.d, layers, 4, radius).to(device) for _, layers, radius, _ in expert_specs(args)]
    wm = Refiner(length, args.d, args.wm_layers, 4, args.wm_radius, idents=len(experts)).to(device)
    return experts, wm


def save_modules(path: Path, modules: dict):
    """Weights as .npz (no pickle): key '<module>.<param>'."""
    flat = {}
    for name, module in modules.items():
        for key, value in module.state_dict().items():
            flat[name + "." + key] = value.detach().cpu().numpy()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **flat)
    tmp.replace(path)


def load_modules(path: Path, modules: dict, device):
    data = np.load(path, allow_pickle=False)
    for name, module in modules.items():
        state = {key[len(name) + 1:]: torch.from_numpy(data[key]).to(device)
                 for key in data.files if key.startswith(name + ".")}
        module.load_state_dict(state)


# ----------------------------------------------------------------------------------------------------- world
class World:
    """Experts (or the world model in their place), their costs and the noise model."""

    def __init__(self, experts, costs, eps: float, wm=None):
        self.experts, self.costs, self.eps, self.wm = experts, list(costs), eps, wm

    @torch.no_grad()
    def step(self, a, b, w, act, noise, use_wm: bool = False):
        """Next windows of rows that run a pass (act < K); noise (B, L, 2) uniforms of this pass."""
        out = w.clone()
        if use_wm:
            out = self.wm(a, b, w, act).argmax(-1)
        else:
            for k, expert in enumerate(self.experts):
                rows = (act == k).nonzero().flatten()
                if len(rows):
                    out[rows] = expert(a[rows], b[rows], w[rows]).argmax(-1)
        if self.eps > 0:
            flip = noise[..., 0] < self.eps
            out = torch.where(flip, (noise[..., 1] * 10).long().clamp(max=9), out)
        return out


@torch.no_grad()
def play(gate, world, a, b, answer, u_act, u_noise, lam, t_max, obs=None, use_wm=False, record=False,
         greedy=False, plan=None, base_mask=None, base="self"):
    """One episode per row. u_act (B, T): the gate's randomness (inverse CDF); u_noise (B, T, L, 2): the luck of
    the passes. obs = (actions (B, T), windows after each decision (B, T, L)) of an observed episode: while a row
    repeats the observed actions its windows are the observed ones (no pass is run). plan (B, T): fixed actions
    instead of the gate (heuristics). Returns reward, correct, cost, decisions, calls (passes run) and, with record,
    the gate's inputs and choices."""
    B, L = answer.shape
    K = len(world.costs)
    dev = answer.device
    costs = torch.tensor(world.costs + [0.0], device=dev)
    w = torch.full((B, L), MASK, dtype=torch.long, device=dev)
    changed = torch.zeros(B, L, dtype=torch.bool, device=dev)
    spent = torch.zeros(B, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    on_path = torch.ones(B, dtype=torch.bool, device=dev)
    decisions = torch.zeros(B, dtype=torch.long, device=dev)
    big = torch.zeros(B, device=dev)
    passes = torch.zeros(B, device=dev)
    calls = 0
    rec = {"w": [], "changed": [], "spent": [], "act": [], "valid": [], "after": []}
    for t in range(t_max):
        if bool(done.all()):
            for key in rec:
                if record:
                    rec[key].append(rec[key][-1] if key != "valid" else torch.zeros_like(done))
            continue
        if plan is not None:
            act = plan[:, t].clone()
        else:
            logits = gate(a, b, w, changed, torch.full((B,), t, dtype=torch.long, device=dev), spent).float()
            if greedy:
                act = logits.argmax(-1)
            else:
                prob = logits.softmax(-1)
                if base_mask is not None and base != "self":
                    uniform = torch.full_like(prob, 1.0 / prob.shape[-1])
                    if base == "lag":       # a slowly following copy of the gate, softened by its temperature
                        other = (world.lag_gate(a, b, w, changed, torch.full((B,), t, dtype=torch.long, device=dev),
                                                spent).float() / world.lag_temp).softmax(-1)
                    else:
                        other = uniform if base == "uniform" else 0.5 * prob + 0.5 * uniform
                    prob = torch.where(base_mask[:, t:t + 1], other, prob)
                cdf = prob.cumsum(-1)
                act = torch.searchsorted(cdf, u_act[:, t:t + 1].contiguous()).squeeze(1).clamp(max=K)
        act = torch.where(done, torch.full_like(act, K), act)
        go = ~done & (act < K)
        new = w.clone()
        if obs is not None:
            on_path = on_path & (act == obs[0][:, t])
            take = go & on_path
            new[take] = obs[1][take, t]
            off = go & ~on_path
        else:
            off = go
        rows = off.nonzero().flatten()
        if len(rows):
            new[rows] = world.step(a[rows], b[rows], w[rows], act[rows], u_noise[rows, t], use_wm)
            calls += len(rows)
        if record:
            rec["w"].append(w)
            rec["changed"].append(changed)
            rec["spent"].append(spent)
            rec["act"].append(act)
            rec["valid"].append(~done)
            rec["after"].append(new)
        decisions += (~done).long()
        big += (go & (act == K - 1)).float()
        passes += go.float()
        changed = torch.where(go[:, None], new != w, torch.zeros_like(changed))
        spent = spent + costs[act] * go.float()
        w = new
        done = done | (act == K)
    correct = (w == answer).all(-1)
    out = {"reward": correct.float() - lam * spent, "correct": correct, "cost": spent, "decisions": decisions,
           "calls": calls, "big": big, "passes": passes, "window": w}
    if record:
        out.update({key: torch.stack(value, 1) for key, value in rec.items()})
    return out


@torch.no_grad()
def replay_noop(world, a, b, answer, acts, u_noise, keep, lam, t_max):
    """The older game: the observed actions in order, passes with keep False skipped (no pass, no cost, no noise)."""
    B, L = answer.shape
    K = len(world.costs)
    costs = torch.tensor(world.costs + [0.0], device=answer.device)
    w = torch.full((B, L), MASK, dtype=torch.long, device=answer.device)
    spent = torch.zeros(B, device=answer.device)
    calls = 0
    for t in range(t_max):
        act = acts[:, t]
        go = (act < K) & keep[:, t]
        rows = go.nonzero().flatten()
        if len(rows):
            w = w.clone()
            w[rows] = world.step(a[rows], b[rows], w[rows], act[rows], u_noise[rows, t])
            calls += len(rows)
        spent = spent + costs[act] * go.float()
    correct = (w == answer).all(-1)
    return correct.float() - lam * spent, calls


# --------------------------------------------------------------------------------------------------- shapley
def size_table(t_max: int, device) -> torch.Tensor:
    """q[n, k]: proposal over coalition sizes 1..n-1, proportional to sqrt(1/k + 1/(n-k)) (Li et al., Thm 4.2)."""
    q = torch.zeros(t_max + 1, t_max + 1, device=device)
    for n in range(2, t_max + 1):
        k = torch.arange(1, n, dtype=torch.float, device=device)
        c = (1 / k + 1 / (n - k)).sqrt()
        q[n, 1:n] = c / c.sum()
    q[:2, 1] = 1.0                       # rows with fewer than 2 players: a valid dummy, masked out later
    return q


def coalitions(players: torch.Tensor, M: int, gen: torch.Generator, table: torch.Tensor):
    """players (B, T) bool. Returns z (B, 2M+1, T) bool (True = intervened) and coef (B, 2M+1, T) with
    phi_t = sum_m coef[m, t] * f(z_m): M sampled coalitions of size 1..n-1, their complements (antithetic), and the
    full coalition, exactly. Unbiased for the Shapley value of the game f over the players."""
    B, T = players.shape
    dev = players.device
    n = players.sum(-1)
    z = torch.zeros(B, 2 * M + 1, T, dtype=torch.bool, device=dev)
    coef = torch.zeros(B, 2 * M + 1, T, device=dev)
    z[:, -1] = players
    coef[:, -1] = players.float() / n.clamp(min=1)[:, None]
    if T >= 2:
        k = torch.multinomial(table[n.clamp(max=table.shape[0] - 1)], M, replacement=True, generator=gen)  # (B, M)
        qk = table[n[:, None].expand(B, M), k]
        scores = torch.rand(B, M, T, generator=gen, device=dev)
        scores = torch.where(players[:, None], scores, torch.full_like(scores, 2.0))
        rank = scores.argsort(-1).argsort(-1)
        prim = rank < k[..., None]
        anti = players[:, None] & ~prim
        many = (n >= 2)[:, None, None]
        prim, anti = prim & many, anti & many
        kf, nf = k.float()[..., None], n.float()[:, None, None]
        q3 = qk[..., None]
        cp = torch.where(prim, 1 / (kf * q3), -1 / ((nf - kf).clamp(min=1) * q3))
        ca = torch.where(anti, 1 / ((nf - kf).clamp(min=1) * q3), -1 / (kf * q3))
        mask = (players[:, None] & many).float() / (2 * M)
        z[:, :M], z[:, M:2 * M] = prim, anti
        coef[:, :M], coef[:, M:2 * M] = cp * mask, ca * mask
    return z, coef


def exact_shapley(f_of_mask, n: int) -> list[float]:
    """Exact Shapley values of the game f over n players (f_of_mask(tuple of bools))."""
    phi = [0.0] * n
    for t in range(n):
        others = [i for i in range(n) if i != t]
        for size in range(n):
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for subset in itertools.combinations(others, size):
                base = [i in subset for i in range(n)]
                with_t = list(base)
                with_t[t] = True
                phi[t] += weight * (f_of_mask(tuple(with_t)) - f_of_mask(tuple(base)))
    return phi


# ---------------------------------------------------------------------------------------------------- logging
class Log:
    def __init__(self, path: Path | None):
        self.path = path
        self.t0 = time.time()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = open(path, "a", encoding="utf-8")
        else:
            self.handle = None

    def __call__(self, *parts):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + f" [{time.time() - self.t0:7.0f}s] " + " ".join(str(p) for p in parts)
        print(line, flush=True)
        if self.handle is not None:
            self.handle.write(line + "\n")
            self.handle.flush()


def code_version() -> str:
    path = Path(__file__).with_name("VERSION")
    return path.read_text().strip() if path.exists() else "unknown"


def by_bins(values: torch.Tensor, chain: torch.Tensor) -> list:
    out = []
    for lo, hi in BINS:
        rows = (chain >= lo) & (chain <= hi)
        out.append(round(values[rows].float().mean().item(), 4) if rows.any() else None)
    return out


# ------------------------------------------------------------------------------------------------- experts
@torch.no_grad()
def training_windows(experts, a, b, answer, gen, max_passes: int):
    """Windows the experts meet: from MASK or from a corrupted answer, after 0..max_passes random expert passes."""
    B, L = answer.shape
    dev = answer.device
    p = torch.rand(B, 1, generator=gen, device=dev) * 0.6
    noise = torch.randint(0, 11, (B, L), generator=gen, device=dev)
    corrupted = torch.where(torch.rand(B, L, generator=gen, device=dev) < p, noise, answer)
    w = torch.where((torch.rand(B, 1, generator=gen, device=dev) < 0.5), corrupted, torch.full_like(answer, MASK))
    passes = torch.randint(0, max_passes + 1, (B,), generator=gen, device=dev)
    for t in range(max_passes):
        go = passes > t
        if not bool(go.any()):
            break
        k = torch.randint(0, len(experts), (B,), generator=gen, device=dev)
        for j, expert in enumerate(experts):
            rows = (go & (k == j)).nonzero().flatten()
            if len(rows):
                w[rows] = expert(a[rows], b[rows], w[rows]).argmax(-1)
    return w


@torch.no_grad()
def fixed_passes(experts, a, b, answer, k: int, passes: int, eps: float, u_noise):
    """Accuracy after 1..passes passes of expert k from MASK -> (passes, B) correct."""
    w = torch.full_like(answer, MASK)
    out = []
    for t in range(passes):
        w = experts[k](a, b, w).argmax(-1)
        if eps > 0:
            w = torch.where(u_noise[:, t, :, 0] < eps, (u_noise[:, t, :, 1] * 10).long().clamp(max=9), w)
        out.append((w == answer).all(-1))
    return torch.stack(out)


def stage_experts(args, log: Log):
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    L = args.n + 1
    experts, wm = build_experts(args, L, dev)
    specs = expert_specs(args)
    for (name, layers, radius, cost), expert in zip(specs, experts):
        log(f"expert {name}: layers {layers}, radius {radius}, cost {cost}, "
            f"params {sum(p.numel() for p in expert.parameters())}")
    opt = torch.optim.Adam([p for e in experts for p in e.parameters()], lr=args.expert_lr)
    test_gen = torch.Generator(device=dev).manual_seed(12345)
    ta, tb, tans, tchain = make_tasks(args.test, args.n, test_gen, dev, "mix")
    t_noise = torch.rand(args.test, args.t_max, L, 2, generator=test_gen, device=dev)
    curve = []
    for step in range(1, args.expert_steps + 1):
        a, b, ans, _ = make_tasks(args.expert_batch, args.n, gen, dev, "mix")
        for e in experts:
            e.eval()
        w = training_windows(experts, a, b, ans, gen, args.t_max)
        for e in experts:
            e.train()
        losses = [F.cross_entropy(e(a, b, w).reshape(-1, 10), ans.reshape(-1)) for e in experts]
        opt.zero_grad()
        sum(losses).backward()
        torch.nn.utils.clip_grad_norm_([p for e in experts for p in e.parameters()], 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.expert_steps:
            for e in experts:
                e.eval()
            row = {"step": step, "loss": [round(x.item(), 4) for x in losses]}
            for (name, *_), k in zip(specs, range(len(experts))):
                acc = fixed_passes(experts, ta, tb, tans, k, args.t_max, 0.0, t_noise)
                row[name + "_acc_by_passes"] = [round(x, 4) for x in acc.float().mean(1).tolist()]
            curve.append(row)
            shown = sorted({p for p in (1, 2, 4, 8, args.t_max) if p <= args.t_max})
            log(f"experts step {step}: loss {row['loss']}, "
                + ", ".join(f"{name} acc after " + "/".join(str(p) for p in shown) + " passes "
                            + "/".join(str(row[name + '_acc_by_passes'][p - 1]) for p in shown)
                            for name, *_ in specs))
    for e in experts:
        e.eval()
        for p in e.parameters():
            p.requires_grad_(False)

    # H1: accuracy by passes and by carry chain, with and without luck
    h1 = {"bins": BINS}
    counts = [int(((tchain >= lo) & (tchain <= hi)).sum()) for lo, hi in BINS]
    h1["count_by_bin"] = counts
    for eps in sorted({0.0, *args.eps_list}):
        for (name, *_), k in zip(specs, range(len(experts))):
            acc = fixed_passes(experts, ta, tb, tans, k, args.t_max, eps, t_noise)
            table = [by_bins(acc[p], tchain) for p in range(args.t_max)]
            h1[f"{name}_eps{eps}"] = {"acc": [round(x, 4) for x in acc.float().mean(1).tolist()], "by_bin": table}
            log(f"H1 {name} eps {eps}: acc by passes " + " ".join(f"{p + 1}:{x:.3f}" for p, x in
                                                                  enumerate(acc.float().mean(1).tolist())))
            for p in sorted({p for p in (1, 2, 4, 8, args.t_max) if p <= args.t_max}):
                log(f"H1 {name} eps {eps} after {p} passes, by chain bin {BINS}: {table[p - 1]}")
    log(f"H1 test set by chain bin {BINS}: counts {counts}")

    # world model: one network imitating every expert's next window
    wopt = torch.optim.Adam(wm.parameters(), lr=args.expert_lr)
    wm_curve = []
    for step in range(1, args.wm_steps + 1):
        a, b, ans, _ = make_tasks(args.expert_batch, args.n, gen, dev, "mix")
        w = training_windows(experts, a, b, ans, gen, args.t_max)
        ident = torch.randint(0, len(experts), (len(a),), generator=gen, device=dev)
        with torch.no_grad():
            target = torch.zeros_like(w)
            for k, expert in enumerate(experts):
                rows = (ident == k).nonzero().flatten()
                target[rows] = expert(a[rows], b[rows], w[rows]).argmax(-1)
        wm.train()
        loss = F.cross_entropy(wm(a, b, w, ident).reshape(-1, 10), target.reshape(-1))
        wopt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        wopt.step()
        if step % args.log_every == 0 or step == args.wm_steps:
            wm.eval()
            with torch.no_grad():
                w = training_windows(experts, ta, tb, tans, test_gen, args.t_max)
                agree = {}
                for k, (name, *_) in enumerate(specs):
                    ident = torch.full((len(ta),), k, dtype=torch.long, device=dev)
                    same = (wm(ta, tb, w, ident).argmax(-1) == experts[k](ta, tb, w).argmax(-1))
                    agree[name] = {"positions": round(same.float().mean().item(), 4),
                                   "windows": round(same.all(-1).float().mean().item(), 4)}
            wm_curve.append({"step": step, "loss": round(loss.item(), 4), "agree": agree})
            log(f"world model step {step}: loss {loss.item():.4f}, agrees with the experts (whole windows) "
                + ", ".join(f"{k} {v['windows']}" for k, v in agree.items()))
    out = Path(args.out)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    modules = {f"expert{k}": e for k, e in enumerate(experts)}
    modules["wm"] = wm
    save_modules(out / "weights" / f"experts_s{args.seed}.npz", modules)
    return {"h1": h1, "curve": curve, "wm_curve": wm_curve}


# ------------------------------------------------------------------------------------------------- control
def heuristics(world, a, b, answer, chain, u_noise, lam, t_max):
    """Fixed plans (the same for every task), 'repeat an expert until the window stops changing', and a per-task
    oracle that picks the best plan for each task knowing its noise (an upper bound)."""
    B, L = answer.shape
    K = len(world.costs)
    dev = answer.device
    plans = []
    for p in range(1, t_max + 1):
        for k in range(K):
            plans.append(((k,) * p, f"{'SB'[k]}x{p}"))
    for q in range(1, 4):
        for r in range(1, t_max - q + 1):
            plans.append(((1,) * q + (0,) * r, f"Bx{q}+Sx{r}"))
    rewards, results = [], {}
    for seq, name in plans:
        plan = torch.full((B, t_max), K, dtype=torch.long, device=dev)
        plan[:, :len(seq)] = torch.tensor(seq, device=dev)
        out = play(None, world, a, b, answer, None, u_noise, lam, t_max, plan=plan)
        rewards.append(out["reward"])
        results[name] = (out["reward"].mean().item(), out["correct"].float().mean().item(), out["cost"].mean().item())
    best_name = max(results, key=lambda key: results[key][0])
    stacked = torch.stack(rewards, 1)
    oracle = torch.maximum(stacked.max(1).values, torch.zeros(B, device=dev))   # STOP at once = 0
    until = {}
    for k in range(K):
        w = torch.full_like(answer, MASK)
        spent = torch.zeros(B, device=dev)
        live = torch.ones(B, dtype=torch.bool, device=dev)
        for t in range(t_max):
            new = w.clone()
            rows = live.nonzero().flatten()
            if len(rows) == 0:
                break
            new[rows] = world.step(a[rows], b[rows], w[rows], torch.full((len(rows),), k, device=dev),
                                   u_noise[rows, t])
            spent = spent + world.costs[k] * live.float()
            live = live & (new != w).any(-1)
            w = new
        correct = (w == answer).all(-1)
        reward = correct.float() - lam * spent
        until[f"{'SB'[k]} until no change"] = (reward.mean().item(), correct.float().mean().item(),
                                               spent.mean().item(), by_bins(reward, chain))
    best = results[best_name]
    return {"best_fixed_plan": {"name": best_name, "reward": best[0], "acc": best[1], "cost": best[2],
                                "reward_by_bin": by_bins(stacked[:, list(results).index(best_name)], chain)},
            "until_no_change": {k: {"reward": v[0], "acc": v[1], "cost": v[2], "reward_by_bin": v[3]}
                                for k, v in until.items()},
            "oracle": {"reward": oracle.mean().item(), "reward_by_bin": by_bins(oracle, chain)},
            "plans": {k: {"reward": v[0], "acc": v[1], "cost": v[2]} for k, v in results.items()}}


def window_text(w: torch.Tensor) -> str:
    """Digits most significant first; '_' = not written."""
    return "".join("_" if int(x) == MASK else str(int(x)) for x in w.flip(0))


def episodes_text(a, b, ans, out, K, rows, credit=None, phi=None) -> list:
    """Readable records of the episodes in rows: the task, every decision, the window after it, its credit."""
    names = ["S", "B"][:K] + ["STOP"]
    recs = []
    for r in rows:
        steps = []
        for t in range(out["act"].shape[1]):
            if not bool(out["valid"][r, t]):
                break
            step = {"act": names[int(out["act"][r, t])], "window": window_text(out["after"][r, t])}
            if credit is not None:
                step["credit"] = round(float(credit[r, t]), 4)
            if phi is not None:
                step["phi"] = round(float(phi[r, t]), 4)
            steps.append(step)
        recs.append({"a": window_text(a[r][:-1]), "b": window_text(b[r][:-1]), "answer": window_text(ans[r]),
                     "chain": int(carry_chain(a[r:r + 1], b[r:r + 1])[0]),
                     "reward": round(float(out["reward"][r]), 4), "correct": bool(out["correct"][r]), "steps": steps})
    return recs


def episode_line(rec: dict) -> str:
    steps = " ".join(f"{s['act']}" + (f"({s['credit']:+.2f})" if "credit" in s else "") + f"->{s['window']}"
                     for s in rec["steps"])
    return (f"{rec['a']}+{rec['b']}={rec['answer']} chain {rec['chain']}: {steps} | reward {rec['reward']} "
            f"{'right' if rec['correct'] else 'wrong'}")


def credit_by_kind(out, answer, adv_full, K) -> dict:
    """Mean normalised credit by kind of decision: does the credit point at the useful ones?"""
    valid = out["valid"]
    before = (out["w"] == answer[:, None]).all(-1)
    right_before = (out["w"] == answer[:, None]).sum(-1)
    right_after = (out["after"] == answer[:, None]).sum(-1)
    is_pass = valid & (out["act"] < K)
    is_stop = valid & (out["act"] == K)
    kinds = {"stop_when_right": is_stop & before, "stop_when_wrong": is_stop & ~before,
             "pass_fixes_digits": is_pass & ~before & (right_after > right_before),
             "pass_fixes_nothing": is_pass & ~before & (right_after <= right_before),
             "pass_when_already_right": is_pass & before}
    return {k: (round(adv_full[m].mean().item(), 4), int(m.sum())) for k, m in kinds.items()}


def evaluate(gate, world, test, lam, t_max):
    a, b, ans, chain, noise = test
    gate.eval()
    out = play(gate, world, a, b, ans, None, noise, lam, t_max, greedy=True)
    passes = out["passes"]
    return {"reward": round(out["reward"].mean().item(), 4), "acc": round(out["correct"].float().mean().item(), 4),
            "cost": round(out["cost"].mean().item(), 3), "passes": round(passes.mean().item(), 3),
            "big_share": round((out["big"] / passes.clamp(min=1)).mean().item(), 3),
            "reward_by_bin": by_bins(out["reward"], chain), "acc_by_bin": by_bins(out["correct"], chain),
            "passes_by_bin": by_bins(passes, chain), "big_by_bin": by_bins(out["big"], chain),
            "spearman_passes_chain": spearman(passes, chain.float())}


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = (rx.norm() * ry.norm()).item()
    return round((rx * ry).sum().item() / den, 4) if den > 0 else 0.0


def gate_inputs(a, b, rec, valid):
    """Flatten the recorded states of valid decisions for one forward pass of the gate."""
    B, T = valid.shape
    L = a.shape[1]
    ae = a[:, None].expand(B, T, L)[valid]
    be = b[:, None].expand(B, T, L)[valid]
    t = torch.arange(T, device=a.device)[None].expand(B, T)[valid]
    return ae, be, rec["w"][valid], rec["changed"][valid], t, rec["spent"][valid]


def gpu_mb(dev) -> int:
    return int(torch.cuda.max_memory_allocated(dev) / 2 ** 20) if dev.type == "cuda" else 0


def return_to_go(x: torch.Tensor) -> torch.Tensor:
    return x.flip(1).cumsum(1).flip(1)


def stage_control(args, log: Log):
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(1000 + args.seed)
    L = args.n + 1
    experts, wm = build_experts(args, L, dev)
    path = Path(args.experts) if args.experts else Path(args.out) / "weights" / f"experts_s{args.seed}.npz"
    modules = {f"expert{k}": e for k, e in enumerate(experts)}
    modules["wm"] = wm
    load_modules(path, modules, dev)
    for m in modules.values():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    costs = [spec[3] for spec in expert_specs(args)]
    K = len(costs)
    world = World(experts, costs, args.eps, wm)
    test_gen = torch.Generator(device=dev).manual_seed(12345)
    ta, tb, tans, tchain = make_tasks(args.test, args.n, test_gen, dev, args.chain, args.chain_len)
    t_noise = torch.rand(args.test, args.t_max, L, 2, generator=test_gen, device=dev)
    test = (ta, tb, tans, tchain, t_noise)
    heur = heuristics(world, ta, tb, tans, tchain, t_noise, args.lam, args.t_max)
    log(f"heuristics (lam {args.lam}, eps {args.eps}, chain {args.chain}): best fixed plan "
        f"{heur['best_fixed_plan']['name']} reward {heur['best_fixed_plan']['reward']:.4f} "
        f"acc {heur['best_fixed_plan']['acc']:.4f} cost {heur['best_fixed_plan']['cost']:.2f}; "
        + "; ".join(f"{k} reward {v['reward']:.4f} acc {v['acc']:.4f} cost {v['cost']:.2f}"
                    for k, v in heur["until_no_change"].items())
        + f"; oracle (knows the noise) {heur['oracle']['reward']:.4f}")

    gate = Gate(L, args.gate_d, args.gate_layers, 4, K + 1, args.t_max).to(dev)
    opt = torch.optim.Adam(gate.parameters(), lr=args.lr)
    if args.baseline == "lag":
        world.lag_gate = Gate(L, args.gate_d, args.gate_layers, 4, K + 1, args.t_max).to(dev)
        world.lag_gate.load_state_dict(gate.state_dict())
        world.lag_gate.eval()
        for p in world.lag_gate.parameters():
            p.requires_grad_(False)
        world.lag_temp = args.lag_temp
    value = vopt = None
    if args.arm in ("critic1", "critic0"):
        value = Gate(L, args.gate_d, args.gate_layers, 4, 1, args.t_max).to(dev)
        vopt = torch.optim.Adam(value.parameters(), lr=args.lr)
    table = size_table(args.t_max, dev)
    G = args.group
    calls_real = calls_wm = episodes = 0
    curve, checks = [], []
    stats = {}
    t0 = time.time()

    def note(key, value_):
        stats.setdefault(key, []).append(float(value_))

    first = evaluate(gate, world, test, args.lam, args.t_max)
    curve.append({"update": 0, "episodes": 0, "calls_real": 0, "calls_wm": 0, "test": first})
    log(f"update 0: test reward {first['reward']} acc {first['acc']} cost {first['cost']} passes {first['passes']}")
    for update in range(1, args.updates + 1):
        a, b, ans, chain = make_tasks(args.tasks, args.n, gen, dev, args.chain, args.chain_len)
        a, b, ans, chain = (x.repeat_interleave(G, 0) for x in (a, b, ans, chain))
        B = len(a)
        u_act = torch.rand(B, args.t_max, generator=gen, device=dev)
        u_noise = torch.rand(B, args.t_max, L, 2, generator=gen, device=dev)
        gate.eval()
        out = play(gate, world, a, b, ans, u_act, u_noise, args.lam, args.t_max, record=True)
        episodes += B
        calls_real += out["calls"]
        valid = out["valid"]
        R = out["reward"]
        players = valid.clone()

        if args.arm == "terminal":
            base = R.view(-1, G).mean(1).repeat_interleave(G)
            credit = (R - base)[:, None].expand_as(valid) * valid.float()
        elif args.arm in ("critic1", "critic0"):
            value.eval()
            inputs = gate_inputs(a, b, out, valid)
            with torch.no_grad():
                v = torch.zeros(valid.shape, device=dev)
                v[valid] = value(*inputs).squeeze(-1)
            nxt = torch.cat([v[:, 1:], torch.zeros(B, 1, device=dev)], 1)
            last = valid & ~torch.cat([valid[:, 1:], torch.zeros(B, 1, dtype=torch.bool, device=dev)], 1)
            nxt = torch.where(last, R[:, None].expand_as(v), nxt)
            delta = (nxt - v) * valid.float()
            lam_gae = 1.0 if args.arm == "critic1" else 0.0
            credit = torch.zeros_like(delta)
            run = torch.zeros(B, device=dev)
            for t in range(args.t_max - 1, -1, -1):
                run = delta[:, t] + lam_gae * run
                credit[:, t] = run
            credit = credit * valid.float()
            value.train()
            vloss = F.mse_loss(value(*inputs).squeeze(-1), R[:, None].expand_as(v)[valid])
            vopt.zero_grad()
            vloss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0)
            vopt.step()
            note("value_loss", vloss.item())
        elif args.arm in ("phi", "phi_wm"):
            phi, c_real, c_wm = phi_values(gate, world, a, b, ans, u_act, u_noise, out, players, args, gen, table,
                                           use_wm=args.arm == "phi_wm")
            calls_real += c_real
            calls_wm += c_wm
            credit = return_to_go(phi) * valid.float()
            note("phi_abs", phi[valid].abs().mean().item())
            note("phi_sum_minus_R", (phi.sum(1) - R).mean().item())
        elif args.arm == "noop":
            passes = valid & (out["act"] < K)
            z, coef = coalitions(passes, args.M, gen, table)
            Mt = z.shape[1]
            rep = lambda x: x.repeat_interleave(Mt, 0)   # noqa: E731
            r_z, c = replay_noop(world, rep(a), rep(b), rep(ans), rep(out["act"]), rep(u_noise),
                                 ~z.reshape(B * Mt, -1), args.lam, args.t_max)
            calls_real += c
            f = R[:, None] - r_z.view(B, Mt)
            phi = (coef * f[..., None]).sum(1)
            credit = return_to_go(phi) * valid.float()
            note("phi_abs", phi[passes].abs().mean().item() if passes.any() else 0.0)
        else:
            raise ValueError(args.arm)

        scale = credit[valid].std().clamp(min=1e-6) if valid.sum() > 1 else torch.tensor(1.0, device=dev)
        adv = (credit / scale)[valid]
        for kind, (mean_adv, count) in credit_by_kind(out, ans, credit / scale, K).items():
            if count:
                note("credit_" + kind, mean_adv)
            note("share_" + kind, count / max(1, int(valid.sum())))
        gate.train()
        logits = gate(*gate_inputs(a, b, out, valid)).float()
        logp = logits.log_softmax(-1)
        chosen = logp.gather(1, out["act"][valid][:, None]).squeeze(1)
        entropy = -(logp.exp() * logp).sum(-1)
        loss = -(adv.detach() * chosen).mean() - args.entropy * entropy.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if args.baseline == "lag":
            with torch.no_grad():
                for p_lag, p in zip(world.lag_gate.parameters(), gate.parameters()):
                    p_lag.mul_(1 - args.lag_tau).add_(p, alpha=args.lag_tau)

        last_train = (a, b, ans, out, credit / scale, phi if args.arm in ("phi", "phi_wm", "noop") else None)
        acts = out["act"][valid]
        note("train_reward", R.mean().item())
        note("train_acc", out["correct"].float().mean().item())
        note("train_cost", out["cost"].mean().item())
        note("entropy", entropy.mean().item())
        note("decisions", out["decisions"].float().mean().item())
        for k in range(K + 1):
            note(f"share_{'SB'[k] if k < K else 'STOP'}", (acts == k).float().mean().item())

        if args.arm in ("phi_wm",) and update % args.eval_every == 0:
            checks.append(phi_agreement(gate, world, a, b, ans, u_act, u_noise, out, players, args, gen, table, log))

        if update % args.log_every == 0 or update == args.updates:
            mean = {k: round(sum(v) / len(v), 4) for k, v in stats.items()}
            stats = {}
            sec = (time.time() - t0) / update
            log(f"update {update}/{args.updates} ({sec:.2f}s/update, ~{sec * (args.updates - update) / 60:.0f} min "
                f"left, GPU memory peak {gpu_mb(dev)} MiB): episodes {episodes}, real passes {calls_real}, "
                f"world-model passes {calls_wm}, "
                + ", ".join(f"{k} {v}" for k, v in mean.items()))
            row = {"update": update, "episodes": episodes, "calls_real": calls_real, "calls_wm": calls_wm,
                   "train": mean}
            if update % args.eval_every == 0 or update == args.updates:
                row["test"] = evaluate(gate, world, test, args.lam, args.t_max)
                e = row["test"]
                log(f"update {update}: TEST reward {e['reward']} acc {e['acc']} cost {e['cost']} passes {e['passes']} "
                    f"big share {e['big_share']}; by chain bin {BINS}: reward {e['reward_by_bin']} passes "
                    f"{e['passes_by_bin']} big passes {e['big_by_bin']}; spearman(passes, chain) "
                    f"{e['spearman_passes_chain']}")
            curve.append(row)
    final = evaluate(gate, world, test, args.lam, args.t_max)
    gate.eval()
    g_out = play(gate, world, ta, tb, tans, None, t_noise, args.lam, args.t_max, record=True, greedy=True)
    rows = []
    for lo, hi in BINS:
        idx = ((tchain >= lo) & (tchain <= hi)).nonzero().flatten()[:4].tolist()
        rows += idx
    examples_test = episodes_text(ta, tb, tans, g_out, K, rows)
    log("examples, greedy gate on test tasks (S small, B big, credit not shown):")
    for rec in examples_test:
        log("  " + episode_line(rec))
    ea, eb, eans, eout, ecredit, ephi = last_train
    examples_train = episodes_text(ea, eb, eans, eout, K, list(range(min(12, len(ea)))), ecredit, ephi)
    log("examples, last training update (credit = normalised credit of each decision):")
    for rec in examples_train:
        log("  " + episode_line(rec))
    tests = [row["test"]["reward"] for row in curve if "test" in row]
    out_dir = Path(args.out)
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)
    mods = {"gate": gate}
    if value is not None:
        mods["value"] = value
    save_modules(out_dir / "weights" / f"{args.name}.npz", mods)
    return {"heuristics": heur, "curve": curve, "final": final, "mean_test_reward_over_curve": sum(tests) / len(tests),
            "phi_wm_checks": checks, "episodes": episodes, "calls_real": calls_real, "calls_wm": calls_wm,
            "examples_test": examples_test, "examples_train": examples_train, "gpu_mb": gpu_mb(dev)}


def phi_values(gate, world, a, b, ans, u_act, u_noise, out, players, args, gen, table, use_wm, z_coef=None,
               fresh=None):
    """phi (B, T) of the observed episodes: coalitions drawn anew from the gate, the rest replayed."""
    B, T = players.shape
    z, coef = z_coef if z_coef is not None else coalitions(players, args.M, gen, table)
    Mt = z.shape[1]
    if fresh is None:
        fresh = torch.rand(B, Mt, T, generator=gen, device=a.device)
    u2 = torch.where(z, fresh, u_act[:, None].expand(B, Mt, T)).reshape(B * Mt, T)
    rep = lambda x: x.repeat_interleave(Mt, 0)   # noqa: E731
    res = play(gate, world, rep(a), rep(b), rep(ans), u2, rep(u_noise), args.lam, args.t_max,
               base_mask=z.reshape(B * Mt, T), base=args.baseline,
               obs=(rep(out["act"]), rep(out["after"])), use_wm=use_wm)
    f = out["reward"][:, None] - res["reward"].view(B, Mt)
    phi = (coef * f[..., None]).sum(1)
    return phi, (0 if use_wm else res["calls"]), (res["calls"] if use_wm else 0)


def phi_agreement(gate, world, a, b, ans, u_act, u_noise, out, players, args, gen, table, log):
    """On a sub-batch: phi from world-model replays against phi from real replays, same coalitions and numbers."""
    gate.eval()
    m = min(128, len(a))
    sub = {k: v[:m] for k, v in out.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == len(a)}
    pl = players[:m]
    zc = coalitions(pl, args.M, gen, table)
    fresh = torch.rand(m, zc[0].shape[1], pl.shape[1], generator=gen, device=a.device)
    real, _, _ = phi_values(gate, world, a[:m], b[:m], ans[:m], u_act[:m], u_noise[:m], sub, pl, args, gen, table,
                            False, zc, fresh)
    model, _, _ = phi_values(gate, world, a[:m], b[:m], ans[:m], u_act[:m], u_noise[:m], sub, pl, args, gen, table,
                             True, zc, fresh)
    x, y = real[pl], model[pl]
    corr = torch.corrcoef(torch.stack([x, y]))[0, 1].item() if x.std() > 0 and y.std() > 0 else float("nan")
    big = x.abs() > 0.01
    sign = ((x.sign() == y.sign()) & big).float().sum().item() / max(1, int(big.sum()))
    row = {"corr": round(corr, 4), "sign_agree_where_real_abs_gt_0.01": round(sign, 4),
           "mean_abs_diff": round((x - y).abs().mean().item(), 5)}
    log(f"phi world model vs real (same coalitions): {row}")
    return row


# ---------------------------------------------------------------------------------------------------- summary
def summary(folder: Path):
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    lines = []
    exp = [r for r in runs if r["config"]["stage"] == "experts"]
    for r in exp:
        h1 = r["result"]["h1"]
        lines.append(f"H1 seed {r['config']['seed']} (test counts by chain bin {h1['count_by_bin']}):")
        for key in sorted(k for k in h1 if k.endswith(tuple(f"eps{e}" for e in (0.0, 0.03, 0.05)))):
            acc = h1[key]["acc"]
            lines.append(f"  {key}: acc after 1/2/4/8/last passes " + "/".join(
                f"{acc[p - 1]:.3f}" for p in (1, 2, 4, 8, len(acc)) if p <= len(acc)))
    groups = {}
    for r in runs:
        c = r["config"]
        if c["stage"] != "control":
            continue
        key = (c["lam"], c["eps"], c["chain"], c["M"])
        label = c["arm"] + ("" if c.get("baseline", "self") == "self" or c["arm"] not in ("phi", "phi_wm")
                            else "_" + c["baseline"])
        if label.endswith("_lag"):
            label += f"_T{c['lag_temp']}_tau{c['lag_tau']}"
        groups.setdefault(key, {}).setdefault(label, []).append(r)
    for key in sorted(groups):
        lines.append(f"\nlam {key[0]}, eps {key[1]}, chain {key[2]}, M {key[3]}: final test reward mean +- sd (n) | "
                     "mean over the curve | acc | cost | spearman(passes, chain) | real passes")
        heur = None
        for arm in [x for x in ARMS if x in groups[key]] + sorted(x for x in groups[key] if x not in ARMS):
            rs = groups[key].get(arm)
            if not rs:
                continue
            heur = rs[0]["result"]["heuristics"]
            fin = [r["result"]["final"]["reward"] for r in rs]
            auc = [r["result"]["mean_test_reward_over_curve"] for r in rs]
            m, s = float(np.mean(fin)), float(np.std(fin))
            lines.append(f"  {arm:14s} {m:.4f} +- {s:.4f} ({len(rs)}) | {np.mean(auc):.4f} | "
                         f"{np.mean([r['result']['final']['acc'] for r in rs]):.4f} | "
                         f"{np.mean([r['result']['final']['cost'] for r in rs]):.2f} | "
                         f"{np.mean([r['result']['final']['spearman_passes_chain'] for r in rs]):.3f} | "
                         f"{np.mean([r['result']['calls_real'] for r in rs]):.3g}")
        if heur:
            lines.append(f"  heuristics: best fixed plan {heur['best_fixed_plan']['name']} "
                         f"{heur['best_fixed_plan']['reward']:.4f}; "
                         + "; ".join(f"{k} {v['reward']:.4f}" for k, v in heur["until_no_change"].items())
                         + f"; oracle {heur['oracle']['reward']:.4f}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary.txt").write_text(text + "\n")


# ------------------------------------------------------------------------------------------------------ check
def check():
    """CPU self-test: Shapley estimator vs exact, replay repeats the episode, efficiency, every arm runs."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    # 1. estimator against exact Shapley on a random game
    for n in (1, 2, 3, 5):
        values = {mask: (0.0 if not any(mask) else float(torch.randn(1, generator=gen)))
                  for mask in itertools.product([False, True], repeat=n)}
        exact = exact_shapley(lambda m: values[m], n)
        T = n + 2
        players = torch.zeros(2000, T, dtype=torch.bool)
        players[:, :n] = True
        z, coef = coalitions(players, 4, gen, size_table(T, "cpu"))
        f = torch.tensor([[values[tuple(row[:n].tolist())] for row in zb] for zb in z[:2000]])
        est = (coef[:2000] * f[..., None]).sum(1).mean(0)[:n]
        err = (est - torch.tensor(exact)).abs().max().item()
        assert err < 0.08 * (1 + max(abs(x) for x in exact)), (n, exact, est)
        sums = (coef[:2000] * f[..., None]).sum(1).sum(1)
        full = values[(True,) * n]
        assert (sums - full).abs().max().item() < 1e-4, "efficiency: sum of phi must equal f(full) exactly"
        print(f"check: Shapley estimator n={n}: max error {err:.4f} vs exact {['%.3f' % x for x in exact]}")
    # 2. tiny world: replay with the same numbers repeats the episode; every arm runs
    args = parse([])
    args.n, args.t_max, args.test, args.expert_steps, args.wm_steps = 5, 7, 128, 60, 20
    args.expert_batch, args.log_every, args.updates, args.tasks, args.group, args.M = 64, 30, 4, 8, 4, 2
    args.eval_every, args.d, args.gate_d, args.device, args.eps_list = 2, 32, 32, "cpu", [0.03]
    folder = Path(__file__).with_name("runs") / "check"
    args.out = str(folder)
    log = Log(None)
    res = stage_experts(args, log)
    acc = res["h1"]["small_eps0.0"]["acc"]
    print(f"check: small expert acc by passes {acc}")
    L = args.n + 1
    experts, wm = build_experts(args, L, "cpu")
    modules = {f"expert{k}": e for k, e in enumerate(experts)}
    modules["wm"] = wm
    load_modules(folder / "weights" / "experts_s0.npz", modules, "cpu")
    for m in modules.values():
        m.eval()
    world = World(experts, [1.0, 3.0], 0.05, wm)
    gate = Gate(L, 32, 1, 4, 3, args.t_max).eval()
    a, b, ans, _ = make_tasks(64, args.n, gen, "cpu")
    u_act, u_noise = torch.rand(64, args.t_max, generator=gen), torch.rand(64, args.t_max, L, 2, generator=gen)
    out = play(gate, world, a, b, ans, u_act, u_noise, 0.02, args.t_max, record=True)
    again = play(gate, world, a, b, ans, u_act, u_noise, 0.02, args.t_max)
    assert torch.equal(out["reward"], again["reward"]), "same numbers must repeat the episode"
    cf = play(gate, world, a, b, ans, u_act, u_noise, 0.02, args.t_max, obs=(out["act"], out["after"]))
    assert torch.equal(out["reward"], cf["reward"]) and cf["calls"] == 0, "on the observed path no pass is run"
    keep = torch.ones(64, args.t_max, dtype=torch.bool)
    r_noop, _ = replay_noop(world, a, b, ans, out["act"], u_noise, keep, 0.02, args.t_max)
    assert torch.allclose(r_noop, out["reward"]), "noop game with every pass kept must repeat the episode"
    print("check: replays repeat the observed episodes")
    for arm in ARMS:
        args.arm, args.name, args.lam, args.eps = arm, f"check_{arm}", 0.02, 0.03
        r = stage_control(args, log)
        print(f"check: arm {arm} ran, final test reward {r['final']['reward']}")
    for base in ("uniform", "mix", "lag"):
        args.arm, args.name, args.baseline = "phi", f"check_phi_{base}", base
        r = stage_control(args, log)
        print(f"check: phi with baseline {base} ran, final test reward {r['final']['reward']}")
    args.baseline = "self"
    for p in folder.glob("weights/*.npz"):
        p.unlink()
    print("check: all passed")


# -------------------------------------------------------------------------------------------------------- main
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["experts", "control"], default="control")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/refine")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=12, help="digits per number")
    p.add_argument("--t_max", type=int, default=16, help="most passes (decisions) per episode")
    p.add_argument("--costs", type=lambda s: [float(x) for x in s.split(",")], default=[1.0, 3.0])
    p.add_argument("--d", type=int, default=64, help="width of experts and world model")
    p.add_argument("--wm_layers", type=int, default=1)
    p.add_argument("--wm_radius", type=int, default=6)
    p.add_argument("--expert_steps", type=int, default=8000)
    p.add_argument("--wm_steps", type=int, default=3000)
    p.add_argument("--expert_batch", type=int, default=512)
    p.add_argument("--expert_lr", type=float, default=1e-3)
    p.add_argument("--eps_list", type=lambda s: [float(x) for x in s.split(",")], default=[0.03],
                   help="noise levels for the H1 tables")
    p.add_argument("--experts", default="", help="weights of the experts (default OUT/weights/experts_sSEED.npz)")
    p.add_argument("--arm", choices=ARMS, default="terminal")
    p.add_argument("--lam", type=float, default=0.02, help="reward = correct - lam * cost")
    p.add_argument("--eps", type=float, default=0.0, help="chance that a pass turns a position into a random digit")
    p.add_argument("--chain", choices=["mix", "fixed"], default="mix")
    p.add_argument("--chain_len", type=int, default=5, help="propagating pairs with --chain fixed")
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--tasks", type=int, default=128, help="tasks per update; each is played --group times")
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--gate_d", type=int, default=64)
    p.add_argument("--gate_layers", type=int, default=2)
    p.add_argument("--lag_tau", type=float, default=0.01, help="baseline lag: copy <- (1 - tau) copy + tau gate")
    p.add_argument("--lag_temp", type=float, default=2.0, help="baseline lag: the copy's logits / temp")
    p.add_argument("--baseline", choices=["self", "uniform", "mix", "lag"], default="self",
                   help="phi: the policy that redraws a coalition's decisions: the gate itself, uniform, half-half, "
                        "a lagging softened copy of the gate")
    p.add_argument("--M", type=int, default=8, help="sampled coalitions per episode (plus as many complements)")
    p.add_argument("--test", type=int, default=4096)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--log_every", type=int, default=50)
    return p.parse_args(argv)


def main():
    args = parse()
    torch.set_num_threads(1)     # tiny models: more CPU threads only fight each other (8 jobs per server)
    if args.check:
        check()
        return
    if args.summary:
        summary(Path(args.summary))
        return
    if not args.name:
        args.name = f"{args.stage}_s{args.seed}" if args.stage == "experts" else f"{args.arm}_s{args.seed}"
    out = Path(args.out)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    result = stage_experts(args, log) if args.stage == "experts" else stage_control(args, log)
    record = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": result}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
