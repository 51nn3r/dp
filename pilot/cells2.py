"""Cells, part 2 (2026-11-30, day). Hypotheses, experiments and criteria: NOTES_cells2.md. Building blocks: cells.py.

graph       the author's check on a known graph of states and probabilities: a factored MDP over binary cells,
            exact V by dynamic programming (optimal V*, or the uniform policy's V), action choice learned by
            cross-entropy towards softmax of candidate scores: vmax = expected V of the next state; phi = expected
            Shapley value of the action's cell in the next state; phid = that minus the cell's Shapley value now
            (the action's gain in its own frame). Variants: noisy V, distractor cells, two agents acting at once.
            The learned policy is scored exactly (policy evaluation).
learn       registers without oracles (and with them as ceilings): the experiments of cells.py (experts, router,
            write, full, moe) with new learned V's:
              bn2   Bayesian-network V: a verifier ver(op, a, b) -> P(each value is right), trained on the tuples
                    seen when a node was written (its arguments still visible), product likelihood on success
                    (noisy-AND); unwritten nodes: rho from node features; Bellman consistency over steps
              goal  state-to-state V (the author's): per node a predictive head = P(the system brings node k to
                    value v) (hindsight labels from the system's own episodes: the world model of Dreamer), the
                    same verifier, and success = product over nodes of the verifier, taken in expectation over the
                    predicted value for nodes not yet written (an imagined step); Bellman consistency over steps
              endtd learned P(success | state) with Bellman consistency over steps
              same  the author's "V is the same model, other input and output": the MoE's own experts answer V's
                    questions (MoE2: a question flag, argument status and step offset added to the expert input;
                    verifier logits and a "this node will end right" logit added to its output); V = product over
                    nodes as bn2; trained by the same losses, which reach the experts' shared weights
              same_im  same, and a node whose arguments are ready is scored by the verifier in expectation over the
                    experts' own acting distribution (the system imagines its next step with itself)
            --corrupt q: during training each step's value is replaced by a wrong one with chance q (errors
            upstream); corrupted steps give no targets. Writer scores: vmax, phi, phid (Shapley gain: the new
            content's value minus the overwritten content's value). Curriculum on the number of active nodes for
            chains and trees.
            --tau_mode rel (part 3 fix): the target's floor on the score spread is relative to the best candidate's
            V of the next state, so targets do not soften when V is small (part 2: they did, and learning collapsed).
vdiag       quality of the learned V's (no oracle) on a noisy oracle system, labels fixed (local correctness at
            write time)
  python cells2.py --check            CPU, seconds: DP, Shapley tables vs brute force, every mode for a few steps
  python cells2.py --summary DIR       tables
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

import cells as C
from refine import Log, code_version


# ============================================================================================ known graph (MDP)
class Graph:
    """Binary cells; targets must all be 1 at the horizon (reward 1). Each agent owns a group of working cells
    and has actions: set its cell to 1 with chance p if the prerequisite cells are 1 (risky actions reset a fixed
    cell to 0 when they fail), plus a no-op. Distractor cells flip at random. Everything is known exactly."""

    def __init__(self, cells, distract, targets, actions, agents, horizon, seed, device, tries=200):
        g = torch.Generator().manual_seed(1000 + seed)
        self.K = cells + distract
        self.cells, self.distract, self.agents, self.H, self.device = cells, distract, agents, horizon, device
        for _ in range(tries):
            perm = torch.randperm(cells, generator=g).tolist()
            self.targets = sorted(perm[:targets])
            groups = [perm[i::agents] for i in range(agents)]
            self.acts = []
            for i in range(agents):
                acts = [None]                                   # no-op
                for _ in range(actions):
                    c = groups[i][int(torch.randint(0, len(groups[i]), (1,), generator=g))]
                    others = [x for x in range(cells) if x != c]
                    npre = int(torch.randint(0, 3, (1,), generator=g))
                    pre = sorted(torch.tensor(others)[torch.randperm(len(others), generator=g)[:npre]].tolist())
                    p = float(0.5 + 0.45 * torch.rand(1, generator=g))
                    harm = int(torch.tensor(self.targets)[torch.randint(0, targets, (1,), generator=g)]) \
                        if float(torch.rand(1, generator=g)) < 0.3 else -1
                    acts.append((c, pre, p, harm))
                self.acts.append(acts)
            self._build()
            self.vstar, self.qstar = self.dp(None)
            if 0.3 <= float(self.start_value(self.vstar[0])) <= 0.95:
                break
        self.vrand, _ = self.dp("uniform")

    def _build(self):
        """next[s, a, o], prob[s, a, o] over joint actions a and outcomes o."""
        S = 2 ** self.K
        dev = self.device
        states = torch.arange(S)
        bits = ((states[:, None] >> torch.arange(self.K)) & 1).bool()          # (S, K)
        self.bits = bits.to(dev)
        per_agent = []                                                          # list over agents: (S, A_i, 2) ...
        for acts in self.acts:
            nxt = torch.zeros(S, len(acts), 2, dtype=torch.long)
            pr = torch.zeros(S, len(acts), 2)
            for a, act in enumerate(acts):
                if act is None:
                    nxt[:, a, 0], pr[:, a, 0] = 0, 1.0                          # delta = no change
                    nxt[:, a, 1], pr[:, a, 1] = 0, 0.0
                    continue
                c, pre, p, harm = act
                ok = torch.ones(S, dtype=torch.bool)
                for q in pre:
                    ok &= bits[:, q]
                # outcome 0: success (set c), outcome 1: failure (harm or nothing); encode as (set mask, clear mask)
                nxt[:, a, 0] = torch.where(ok, torch.full((S,), 1 << c), torch.zeros(S, dtype=torch.long))
                pr[:, a, 0] = torch.where(ok, torch.full((S,), p), torch.ones(S))
                nxt[:, a, 1] = torch.where(ok & torch.tensor(harm >= 0), torch.full((S,), -(1 << max(harm, 0)) - 1),
                                           torch.zeros(S, dtype=torch.long))
                pr[:, a, 1] = torch.where(ok, torch.full((S,), 1 - p), torch.zeros(S))
            per_agent.append((nxt, pr))
        # joint: product of agents' outcomes and distractor flips
        A = [len(a) for a in self.acts]
        self.A = A
        joint = list(itertools.product(*[range(x) for x in A]))
        outs = list(itertools.product([0, 1], repeat=self.agents))
        dflips = list(itertools.product([0, 1], repeat=self.distract))
        O = len(outs) * len(dflips)
        nxt = torch.zeros(S, len(joint), O, dtype=torch.long)
        prob = torch.zeros(S, len(joint), O)
        for j, acts in enumerate(joint):
            for oi, out in enumerate(outs):
                s = states.clone()
                pr = torch.ones(S)
                clear = torch.zeros(S, dtype=torch.long)
                for i in range(self.agents):
                    code = per_agent[i][0][:, acts[i], out[i]]
                    pr = pr * per_agent[i][1][:, acts[i], out[i]]
                    s = torch.where(code > 0, s | code.clamp(min=0), s)
                    clear = torch.where(code < 0, clear | (-(code + 1)), clear)
                s = s & ~clear
                for di, fl in enumerate(dflips):
                    sd = s.clone()
                    for d in range(self.distract):
                        bit = 1 << (self.cells + d)
                        sd = torch.where(torch.tensor(bool(fl[d])), sd ^ bit, sd)
                    nxt[:, j, oi * len(dflips) + di] = sd
                    prob[:, j, oi * len(dflips) + di] = pr * (0.5 ** self.distract)
        self.next, self.prob = nxt.to(dev), prob.to(dev)
        self.joint = torch.tensor(joint, device=dev)
        goal = torch.ones(S, dtype=torch.bool)
        for q in self.targets:
            goal &= bits[:, q]
        self.goal = goal.float().to(dev)

    def dp(self, policy):
        """V[t] (H+1, S) and Q[t] (H, S, joint); policy None = optimal, 'uniform' = uniform joint policy,
        or a tensor (H, S) of joint actions."""
        V = [None] * (self.H + 1)
        Q = [None] * self.H
        V[self.H] = self.goal
        for t in range(self.H - 1, -1, -1):
            q = (self.prob * V[t + 1][self.next]).sum(-1)                       # (S, joint)
            Q[t] = q
            if policy is None:
                V[t] = q.max(1).values
            elif isinstance(policy, str):
                V[t] = q.mean(1)
            else:
                V[t] = q.gather(1, policy[t][:, None]).squeeze(1)
        return torch.stack(V), torch.stack(Q)

    def start_value(self, v0):
        """Expected value at t = 0: working cells 0, distractors uniform."""
        S = 2 ** self.K
        start = (torch.arange(S, device=self.device) & ((1 << self.cells) - 1)) == 0
        return v0[start].mean()

    def shapley_table(self, V, baseline):
        """phi[t, s, c]: Shapley value of cell c in state s for V[t], absent cells 0 ('zero') or averaged over
        both values ('random')."""
        K, S = self.K, 2 ** self.K
        dev = self.device
        masks = torch.arange(S, device=dev)                                     # coalition = bitmask of kept cells
        states = torch.arange(S, device=dev)
        out = torch.zeros(V.shape[0], S, K, device=dev)
        size = ((masks[:, None] >> torch.arange(K, device=dev)) & 1).sum(1)
        w = torch.tensor([math.factorial(s) * math.factorial(K - s - 1) / math.factorial(K) for s in range(K)],
                         device=dev)
        for t in range(V.shape[0]):
            if baseline == "zero":
                vm = V[t][states[:, None] & masks[None, :]]                     # (S, M)
            else:
                grid = V[t].view(*([2] * K))                                    # axis j = bit K-1-j
                vm = torch.zeros(S, S, device=dev)
                for m in range(S):
                    absent = [K - 1 - j for j in range(K) if not (m >> j) & 1]
                    avg = grid.mean(dim=absent, keepdim=True) if absent else grid
                    vm[:, m] = avg.expand(*([2] * K)).reshape(S)
            for c in range(K):
                bit = 1 << c
                without = masks[(masks & bit) == 0]
                diff = vm[:, without | bit] - vm[:, without]
                out[t, :, c] = (w[size[without]][None] * diff).sum(1)
        return out


class GPolicy(nn.Module):
    def __init__(self, G, width=128):
        super().__init__()
        self.G = G
        self.net = nn.Sequential(nn.Linear(G.K + G.H, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, sum(G.A)))

    def forward(self, s, t):
        x = torch.cat([self.G.bits[s].float(), F.one_hot(t, self.G.H).float()], -1)
        return self.net(x).split(self.G.A, -1)


def joint_index(G, acts):
    """acts (R, agents) -> joint index."""
    idx = torch.zeros(acts.shape[0], dtype=torch.long, device=acts.device)
    for i in range(G.agents):
        idx = idx * G.A[i] + acts[:, i]
    return idx


def exp_graph(args, log, dev, gen):
    G = Graph(args.g_cells, args.g_distract, args.g_targets, args.g_actions, args.g_agents, args.g_horizon,
              args.seed, dev)
    Vk = G.vstar if args.g_value == "star" else G.vrand
    if args.g_noise > 0:
        ng = torch.Generator(device=dev).manual_seed(77 + args.seed)
        Vk = (Vk + args.g_noise * torch.randn(Vk.shape, generator=ng, device=dev)).clamp(0, 1)
        Vk[-1] = G.goal                                                         # the reward itself is known
    arm = args.g_arm
    base = "zero" if arm.endswith("zero") else "random"
    phi = G.shapley_table(Vk, base) if arm.startswith("phi") else None
    J_star = float(G.start_value(G.vstar[0]))
    J_rand = float(G.start_value(G.vrand[0]))
    log(f"graph: cells {G.cells} + {G.distract} distractors, targets {G.targets}, agents {G.agents}, actions {G.A}, "
        f"horizon {G.H}; J* {J_star:.4f}, J(uniform) {J_rand:.4f}; known V = {args.g_value}, noise {args.g_noise}, "
        f"arm {arm}")
    pol = GPolicy(G).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    S = 2 ** G.K
    start_states = torch.arange(S, device=dev)[(torch.arange(S, device=dev) & ((1 << G.cells) - 1)) == 0]

    def evaluate():
        with torch.no_grad():
            acts = []
            for t in range(G.H):
                lg = pol(torch.arange(S, device=dev), torch.full((S,), t, dtype=torch.long, device=dev))
                acts.append(joint_index(G, torch.stack([x.argmax(-1) for x in lg], 1)))
            V, _ = G.dp(torch.stack(acts))
            return float(G.start_value(V[0]))

    curve = []
    cell_of = [torch.tensor([(-1 if a is None else a[0]) for a in acts], device=dev) for acts in G.acts]
    for step in range(1, args.updates + 1):
        s = start_states[torch.randint(0, len(start_states), (args.batch,), generator=gen, device=dev)]
        losses = []
        for t in range(G.H):
            tt = torch.full_like(s, t)
            with torch.no_grad():
                lg = pol(s, tt)
                acts = torch.stack([C.sample(x, args.eps_v, gen, False) for x in lg], 1)
            lgg = pol(s, tt)
            for i in range(G.agents):
                cand = torch.arange(G.A[i], device=dev)
                R = len(s)
                ja = acts[:, None, :].repeat(1, G.A[i], 1)
                ja[:, :, i] = cand[None]
                jidx = joint_index(G, ja.view(-1, G.agents)).view(R, G.A[i])
                nx = G.next[s[:, None], jidx]                                    # (R, A_i, O)
                pr = G.prob[s[:, None], jidx]
                sv = (pr * Vk[t + 1][nx]).sum(-1)                                # expected V of the next state
                if arm == "vmax":
                    sc = sv
                else:
                    c = cell_of[i][cand]                                         # (A_i,)
                    cc = c.clamp(min=0)[None, :, None].expand_as(nx)
                    ph = phi[t + 1][nx, cc]                                      # (R, A_i, O)
                    sc = (pr * ph).sum(-1)
                    if arm.startswith("phid"):
                        sc = sc - phi[t + 1][s[:, None].expand(-1, G.A[i]), c.clamp(min=0)[None].expand(R, -1)]
                    sc = torch.where((c < 0)[None], torch.zeros_like(sc), sc)
                q = target2(sc, args, sv.max(-1).values)
                losses.append(-(q * lgg[i].log_softmax(-1)).sum(-1).mean())
            with torch.no_grad():
                j = joint_index(G, acts)
                o = torch.multinomial(G.prob[s, j], 1, generator=gen).squeeze(1)
                s = G.next[s, j, o]
        loss = sum(losses) / len(losses)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.updates:
            J = evaluate()
            curve.append({"step": step, "J": round(J, 4), "ratio": round(J / J_star, 4)})
            log(f"graph step {step}: J {J:.4f} = {J / J_star:.3f} of J* (uniform {J_rand / J_star:.3f}), loss {loss.item():.4f}")
    J = evaluate()
    return {"J": J, "J_star": J_star, "J_uniform": J_rand, "ratio": J / J_star, "curve": curve,
            "first_step_ratio_0.95": next((c["step"] for c in curve if c["ratio"] >= 0.95), None)}


# ============================================================================================ registers: V's
def node_local(W, val, tag, op, t):
    """Per node: op, argument values and their status (present / later / destroyed), own value, step offset."""
    R = val.shape[0]
    dev = val.device
    N, P1 = W.N, W.P + 1
    nodes = (W.n_in + torch.arange(N, device=dev))[None].expand(R, -1)
    nv = C.lookup(W, val, tag, nodes)
    av = C.lookup(W, val, tag, W.refs.flatten()[None].expand(R, -1)).view(R, N, 2)
    ref = W.refs[None].expand(R, -1, -1)
    later = (ref >= W.n_in) & ((ref - W.n_in) >= t[:, None, None])
    status = torch.where(av < W.P, 0, torch.where(later, 1, 2))
    rel = (torch.arange(N, device=dev)[None] - t[:, None]).clamp(-N, N) + N
    x = torch.cat([F.one_hot(op, W.O + 1), F.one_hot(av[..., 0], P1), F.one_hot(av[..., 1], P1),
                   F.one_hot(status[..., 0], 3), F.one_hot(status[..., 1], 3), F.one_hot(nv, P1),
                   F.one_hot(rel, 2 * N + 1)], -1).float()
    return x, nv, av, status


def node_local_dim(W):
    return W.O + 1 + 3 * (W.P + 1) + 6 + 2 * W.N + 1


class Ver(nn.Module):
    """Verifier: (op, a, b) -> logits that each value is the right result (shared by all nodes)."""

    def __init__(self, W, width=128):
        super().__init__()
        self.W = W
        P1 = W.P + 1
        self.net = nn.Sequential(nn.Linear(W.O + 1 + 2 * P1, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, W.P))

    def forward(self, o, a, b):
        W = self.W
        x = torch.cat([F.one_hot(o, W.O + 1), F.one_hot(a, W.P + 1), F.one_hot(b, W.P + 1)], -1).float()
        return self.net(x)


def bce_logp(logp, y):
    """Binary cross-entropy for a probability given as its log (product likelihood)."""
    logp = logp.clamp(max=-1e-6)
    return -(y * logp + (1 - y) * torch.log(-torch.expm1(logp))).mean()


class VBN2(nn.Module):
    def __init__(self, W, width=128):
        super().__init__()
        self.W = W
        self.ver = Ver(W, width)
        self.rho = nn.Sequential(nn.Linear(node_local_dim(W), width), nn.GELU(), nn.Linear(width, 1))

    def log_factors(self, val, tag, op, t):
        W = self.W
        x, nv, av, st = node_local(W, val, tag, op, t)
        active = op < W.O
        written = nv < W.P
        args_ok = (st == 0).all(-1)
        lv = F.logsigmoid(self.ver(op, av[..., 0], av[..., 1]).gather(-1, nv.clamp(max=W.P - 1)[..., None]).squeeze(-1))
        lr = F.logsigmoid(self.rho(x).squeeze(-1))
        logf = torch.where(written, torch.where(args_ok, lv, torch.zeros_like(lv)), lr)
        return torch.where(active, logf, torch.zeros_like(logf))

    def forward(self, val, tag, op, t, truth=None):
        return self.log_factors(val, tag, op, t).sum(1).exp()


class VGoal(VBN2):
    """State-to-state V: predictive head per node (what value the system brings node k to), verifier, success as
    the product of per-node factors; a node not yet written but with both arguments present gets the verifier in
    expectation over its predicted value (one imagined step)."""

    def __init__(self, W, width=128):
        super().__init__(W, width)
        self.trunk = nn.Sequential(nn.Linear(node_local_dim(W), width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(2 * width, width), nn.GELU())
        self.dyn = nn.Linear(width, W.P)
        self.rho2 = nn.Linear(width, 1)

    def hidden(self, x, active):
        h = self.trunk(x)
        ctx = (h * active[..., None].float()).sum(1, keepdim=True) / active.float().sum(1)[:, None, None].clamp(min=1)
        return self.mix(torch.cat([h, ctx.expand_as(h)], -1))

    def log_factors(self, val, tag, op, t, with_dyn=False):
        W = self.W
        x, nv, av, st = node_local(W, val, tag, op, t)
        active = op < W.O
        written = nv < W.P
        args_ok = (st == 0).all(-1)
        h = self.hidden(x, active)
        dyn = self.dyn(h).log_softmax(-1)                                       # (R, N, P)
        ver = F.logsigmoid(self.ver(op, av[..., 0], av[..., 1]))                # (R, N, P)
        lv = ver.gather(-1, nv.clamp(max=W.P - 1)[..., None]).squeeze(-1)
        li = torch.logsumexp(dyn + ver, -1)                                     # imagined: E_v~dyn ver(v)
        lr = F.logsigmoid(self.rho2(h).squeeze(-1))
        logf = torch.where(written, torch.where(args_ok, lv, torch.zeros_like(lv)), torch.where(args_ok, li, lr))
        logf = torch.where(active, logf, torch.zeros_like(logf))
        return (logf, dyn) if with_dyn else logf


def target2(scores, args, vref=None):
    """Soft target over candidates (R, C). --tau_mode rel: as range (scores divided by their spread), but the floor
    on the spread is --tau_floor times vref (R,), the best candidate's V of the next state (default: the scores'
    max, right for vmax), at least --v_floor; so a small V does not soften the target. Other modes: cells.target."""
    if args.tau_mode != "rel":
        return C.target(scores, args)
    ref = (scores.max(-1).values if vref is None else vref).clamp(min=args.v_floor)
    spread = (scores.max(-1).values - scores.min(-1).values).clamp(min=1e-12)
    spread = torch.maximum(spread, args.tau_floor * ref)
    return (scores / spread[:, None] / args.tau).softmax(-1)


SAME = ("same", "same_im")


class MoE2(C.MoE):
    """The MoE whose experts also answer V's questions. Expert input: the step input (op, a, b) plus extras (zeros
    when acting): [judge flag, future flag, status of a and b (present / later / destroyed), node offset from the
    current step]. Expert output: [P acting logits | P verifier logits: value v is the right result | 1 logit: this
    node will end right]. The router sees the step input only."""

    def __init__(self, W, E, width=128):
        din = W.O + 1 + 2 * (W.P + 1)
        self.extra = 2 + 6 + 2 * W.N + 1
        super().__init__(din + self.extra, E, 2 * W.P + 1, width)
        self.router = nn.Sequential(nn.Linear(din, width), nn.GELU(), nn.Linear(width, E))
        self.din, self.P = din, W.P

    def experts(self, x):
        """Acting: (R, din) -> (R, E, P)."""
        full = torch.cat([x, x.new_zeros(x.shape[0], self.extra)], -1)
        return super().experts(full)[..., :self.P]

    def routed(self, xfull, e):
        """(M, din + extra), expert ids (M,) -> (M, 2P + 1): only the routed expert computes."""
        out = xfull.new_zeros(xfull.shape[0], self.w3.shape[-1])
        for j in torch.unique(e).tolist():
            m = e == j
            h = F.gelu(xfull[m] @ self.w1[j] + self.b1[j])
            h = F.gelu(h @ self.w2[j] + self.b2[j])
            out[m] = h @ self.w3[j] + self.b3[j]
        return out


class VSame(nn.Module):
    """V asked of the system's own MoE2 (the author's real-1+ analogue: the same model, another input and output).
    Per active node: written with its arguments present -> the routed expert's verifier answer for its value;
    written with an argument destroyed -> 1 (as bn2); otherwise the expert's 'will end right' answer, or with
    imagine, for a node whose arguments are ready, the verifier in expectation over the expert's own acting
    distribution (detached: V's losses do not move the acting head through this term). Product over nodes."""

    def __init__(self, W, moe, oracle_route, imagine):
        super().__init__()
        self.W, self.moe, self.oracle_route, self.imagine = W, moe, oracle_route, imagine

    def route(self, x):
        if self.oracle_route:
            return x[:, :self.W.O + 1].argmax(-1).clamp(max=self.moe.E - 1)
        return self.moe.router(x).argmax(-1)

    def step_x(self, o, a, b):
        W = self.W
        return torch.cat([F.one_hot(o, W.O + 1), F.one_hot(a, W.P + 1), F.one_hot(b, W.P + 1)], -1).float()

    def judge_extra(self, M, dev):
        z = torch.zeros(M, self.moe.extra, device=dev)
        z[:, 0] = 1
        return z

    def ver(self, o, a, b):
        """Verifier logits (R, P) for the tuples (o, a, b)."""
        x = self.step_x(o, a, b)
        out = self.moe.routed(torch.cat([x, self.judge_extra(len(x), x.device)], -1), self.route(x))
        return out[:, self.W.P:2 * self.W.P]

    def log_factors(self, val, tag, op, t):
        W = self.W
        R, N = op.shape
        dev = val.device
        _, nv, av, st = node_local(W, val, tag, op, t)
        active = (op < W.O).flatten()
        written = (nv < W.P).flatten()
        args_ok = (st == 0).all(-1).flatten()
        x = self.step_x(op, av[..., 0], av[..., 1]).view(R * N, -1)
        rel = ((torch.arange(N, device=dev)[None] - t[:, None]).clamp(-N, N) + N).flatten()
        stf = st.view(R * N, 2)
        e = self.route(x)
        logf = torch.zeros(R * N, device=dev)
        judge = active & written & args_ok
        imag = active & ~written & args_ok & self.imagine
        fut = active & ~written & ~imag
        if judge.any() or imag.any():
            m = judge | imag
            out = self.moe.routed(torch.cat([x[m], self.judge_extra(int(m.sum()), dev)], -1), e[m])
            ver = F.logsigmoid(out[:, W.P:2 * W.P])
            lv = ver.gather(1, nv.flatten()[m].clamp(max=W.P - 1)[:, None]).squeeze(1)
            if imag.any():
                act = self.moe.routed(torch.cat([x[m], x.new_zeros(int(m.sum()), self.moe.extra)], -1), e[m])
                li = torch.logsumexp(act[:, :W.P].log_softmax(-1).detach() + ver, -1)
                lv = torch.where(imag[m], li, lv)
            logf = logf.index_put((m.nonzero().squeeze(1),), lv)
        if fut.any():
            ex = torch.cat([torch.zeros(int(fut.sum()), 1, device=dev), torch.ones(int(fut.sum()), 1, device=dev),
                            F.one_hot(stf[fut, 0], 3).float(), F.one_hot(stf[fut, 1], 3).float(),
                            F.one_hot(rel[fut], 2 * N + 1).float()], -1)
            out = self.moe.routed(torch.cat([x[fut], ex], -1), e[fut])
            logf = logf.index_put((fut.nonzero().squeeze(1),), F.logsigmoid(out[:, 2 * W.P]))
        return logf.view(R, N)

    def forward(self, val, tag, op, t, truth=None):
        return self.log_factors(val, tag, op, t).sum(1).exp()


def v_losses(Vm, kind, W, recs, fval, ftag, op, success, n_act, bellman):
    """Losses of a learned V from one batch of episodes (no oracle): MIL on write-time tuples, MC and Bellman over
    steps, hindsight predictive heads (goal)."""
    dev = op.device
    R = op.shape[0]
    T = len(recs)
    y = success.float()
    states = [(r["val"], r["tag"], r["k"]) for r in recs] + [(fval, ftag, torch.full((R,), n_act, dtype=torch.long,
                                                                                      device=dev))]
    vals = torch.cat([s[0] for s in states])
    tags = torch.cat([s[1] for s in states])
    ts = torch.cat([s[2] for s in states])
    ops = op.repeat(T + 1, 1)
    out = {}
    if kind == "endtd":
        logit = Vm.logits(vals, tags, ops, ts).squeeze(-1).view(T + 1, R)
        p = torch.sigmoid(logit)
        loss = F.binary_cross_entropy_with_logits(logit, y[None].expand(T + 1, R))
        if bellman > 0:
            loss = loss + bellman * ((p[:-1] - p[1:].detach()) ** 2).mean()
        out["v_loss"] = loss
        return loss, out
    # verifier on tuples seen when each node was written (noisy-AND over the episode's nodes)
    lp = torch.zeros(R, device=dev)
    for r in recs:
        lg = Vm.ver(r["o"], r["a"][:, 0], r["a"][:, 1])
        lp = lp + F.logsigmoid(lg.gather(1, r["v"][:, None]).squeeze(1))
    loss = bce_logp(lp, y)
    out["mil"] = loss.item()
    if kind == "goal":
        logf, dyn = Vm.log_factors(vals, tags, ops, ts, with_dyn=True)
        # hindsight: the value each node got in this episode is the reached goal of every earlier state
        got = torch.stack([r["v"] for r in recs], 1)                            # (R, T) node k -> value
        dl = dyn.view(T + 1, R, W.N, W.P)
        ce, cnt = 0.0, 0
        for t in range(T):
            for k in range(t, T):
                ce = ce + F.cross_entropy(dl[t, :, k], got[:, k], reduction="sum")
                cnt += R
        loss = loss + ce / max(1, cnt)
        out["dyn_ce"] = (ce / max(1, cnt)).item()
    else:
        logf = Vm.log_factors(vals, tags, ops, ts)
    logv = logf.sum(1).view(T + 1, R)
    loss = loss + bce_logp(logv.flatten(), y.repeat(T + 1))
    if bellman > 0:
        v = logv.exp()
        loss = loss + bellman * ((v[:-1] - v[1:].detach()) ** 2).mean()
    out["v_loss"] = loss
    return loss, out


def make_learned_v(kind, W):
    if kind == "endtd":
        return C.VEnd(W)
    if kind == "bn2":
        return VBN2(W)
    if kind == "goal":
        return VGoal(W)
    return None


# ============================================================================================ registers: learning
def rollout2(W, tasks, cfg, moe, writer, fixed, gen, greedy=False, oracle_route=False, oracle_expert=False,
             write_mode="oracle", corrupt=0.0):
    """cells.rollout with --corrupt: a step's value is replaced by a wrong one with chance corrupt (rec 'bad')."""
    val, tag, op = tasks["val"].clone(), tasks["tag"].clone(), tasks["op"]
    R = val.shape[0]
    dev = val.device
    ar = torch.arange(R, device=dev)
    recs = []
    for k in range(tasks["n_act"]):
        kk = torch.full((R,), k, dtype=torch.long, device=dev)
        x, o, a = C.step_input(W, val, tag, op, kk)
        if fixed is not None:
            all_lg = fixed.logits(o, a)
        else:
            all_lg = moe.experts(x)
        E = all_lg.shape[1]
        if oracle_route:
            e = fixed.place[o.clamp(max=W.O - 1)] if fixed is not None else o.clamp(max=E - 1)
        else:
            e = C.sample(moe.router(x), cfg.eps_r, gen, greedy)
        lg = all_lg[ar, e]
        v = C.sample(lg, 0.0 if fixed is not None else cfg.eps_v, gen, greedy or fixed is not None)
        bad = torch.zeros(R, dtype=torch.bool, device=dev)
        if corrupt > 0 and not greedy:
            bad = torch.rand(R, generator=gen, device=dev) < corrupt
            right = C.local_value(W, o, a).clamp(max=W.P - 1)
            wrong = (right + torch.randint(1, W.P, (R,), generator=gen, device=dev)) % W.P
            v = torch.where(bad, wrong, v)
        if write_mode == "oracle":
            c = C.oracle_write(W, val, tag, k)
        elif write_mode == "random":
            c = torch.randint(0, W.K, (R,), generator=gen, device=dev)
        else:
            c = C.sample(writer(val, tag, op, kk), cfg.eps_wr, gen, greedy)
        recs.append({"val": val.clone(), "tag": tag.clone(), "k": kk, "x": x, "o": o, "a": a, "e": e, "v": v, "c": c,
                     "all_lg": all_lg, "bad": bad, "local_ok": v == C.local_value(W, o, a),
                     "glob_ok": v == tasks["truth"][:, k]})
        val, tag = val.clone(), tag.clone()
        val[ar, c] = v
        tag[ar, c] = W.n_in + k
    last = W.n_in + tasks["n_act"] - 1
    fin = C.lookup(W, val, tag, torch.full((R, 1), last, device=dev)).squeeze(1)
    return recs, fin == tasks["truth"][:, tasks["n_act"] - 1], val, tag


def exp_learn(args, W, log, dev, gen):
    exp = args.exp2
    md = C.modes(exp)
    E = args.experts if exp in ("moe", "full") else (2 * W.O if exp == "router" else W.O)
    din = W.O + 1 + 2 * (W.P + 1)
    same = args.V in SAME and args.arm == "score"
    if same and exp in ("router", "write"):
        raise SystemExit("--V same / same_im: V is asked of the learned experts, so --exp2 experts, full or moe")
    moe = (MoE2(W, E) if same else C.MoE(din, E, W.P)).to(dev)
    fixed = C.Fixed(W, E, args.seed) if exp in ("router", "write") else None
    writer = C.Writer(W).to(dev) if md["write_mode"] == "learn" else None
    if same:
        vlearn = VSame(W, moe, md["oracle_route"], args.V == "same_im")
    else:
        vlearn = make_learned_v(args.V, W) if args.arm == "score" else None
    vlearn = vlearn.to(dev) if vlearn is not None else None
    V = C.make_v(args.V, W, vlearn) if args.V in ("glob", "loc") else vlearn
    params = list(moe.parameters()) + (list(writer.parameters()) if writer is not None else [])
    opt = torch.optim.Adam(params, lr=args.lr)
    # same model: one optimizer for the shared weights (V's steps and the learners' steps move the same experts)
    vopt = opt if same else (torch.optim.Adam(vlearn.parameters(), lr=args.v_lr) if vlearn is not None else None)
    curr = args.curriculum
    n_act = 1 if curr else W.N
    learn_router = exp in ("router", "full", "moe")
    learn_experts = exp in ("experts", "full", "moe")
    learn_writer = writer is not None
    curve, t0 = [], time.time()
    calls = 0
    vbuf = []
    for step in range(1, args.updates + 1):
        G = args.group if args.arm == "rl" else 1
        tasks = W.tasks(args.batch // G, gen, n_act)
        if G > 1:
            tasks = {k: (v.repeat_interleave(G, 0) if torch.is_tensor(v) else v) for k, v in tasks.items()}
        stats = {}
        if args.arm == "backprop" and exp == "experts":
            loss = C.backprop_loss(W, tasks, moe)
            opt.zero_grad()
            loss.backward()
            opt.step()
            stats["loss"] = loss.item()
        else:
            with torch.no_grad():
                recs, success, fval, ftag = rollout2(W, tasks, args, moe, writer, fixed, gen, corrupt=args.corrupt, **md)
            R = len(success)
            calls += R * len(recs)
            stats["train_success"] = success.float().mean().item()
            if vlearn is not None:
                # V learns faster than the learners it scores (a critic ahead of its actor): --v_steps passes;
                # older batches stay in a small buffer so V is not fitted to one batch only
                vbuf.append((recs, success, fval, ftag, tasks["op"], n_act))
                del vbuf[:-args.v_buffer]
                for _ in range(args.v_steps):
                    b = vbuf[int(torch.randint(0, len(vbuf), (1,), generator=gen, device=dev))]
                    vloss, vout = v_losses(vlearn, args.V, W, b[0], b[2], b[3], b[4], b[1], b[5], args.bellman)
                    vopt.zero_grad(set_to_none=True)
                    vloss.backward()
                    torch.nn.utils.clip_grad_norm_(vlearn.parameters(), 1.0)
                    vopt.step()
                stats.update({k: (v.item() if torch.is_tensor(v) else v) for k, v in vout.items()})
            losses = []
            if args.arm == "rl":
                base = success.float().view(-1, G).mean(1).repeat_interleave(G)
                adv = success.float() - base
                for r in recs:
                    if learn_experts:
                        lg = moe.experts(r["x"])[torch.arange(R, device=dev), r["e"]]
                        losses.append(-(adv * lg.log_softmax(-1).gather(1, r["v"][:, None]).squeeze(1)).mean())
                    if learn_router:
                        losses.append(-(adv * moe.router(r["x"]).log_softmax(-1).gather(1, r["e"][:, None]).squeeze(1)).mean())
                    if learn_writer:
                        wl = writer(r["val"], r["tag"], tasks["op"], r["k"])
                        losses.append(-(adv * wl.log_softmax(-1).gather(1, r["c"][:, None]).squeeze(1)).mean())
            elif args.arm == "score":
                for r in recs:
                    keep = ~r["bad"]
                    if not keep.any():
                        continue
                    tagw = W.n_in + r["k"]
                    kn = r["k"] + 1
                    allv = torch.arange(W.P, device=dev)[None].expand(R, -1)
                    if learn_experts or learn_router:
                        with torch.no_grad():
                            sc = C.candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"], kn, r["c"],
                                                    tagw, allv, args.score, args.players, args.mask, gen,
                                                    budget=args.budget)
                            # --tau_mode rel: the reference is the best candidate value's V of the next state
                            vref = sc.max(-1).values if args.score == "vmax" else None
                            if args.score != "vmax" and args.tau_mode == "rel":
                                vref = C.candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"], kn,
                                                          r["c"], tagw, allv, "vmax").max(-1).values
                        if learn_experts:
                            lg = moe.experts(r["x"])[torch.arange(R, device=dev), r["e"]]
                            q = target2(sc, args, vref)
                            losses.append(-(q * lg.log_softmax(-1)).sum(-1)[keep].mean())
                        if learn_router:
                            ev = r["all_lg"].argmax(-1)
                            qr = target2(sc.gather(1, ev), args, vref)
                            rl_ = moe.router(r["x"])
                            losses.append(-(qr * rl_.log_softmax(-1)).sum(-1)[keep].mean())
                            frac = F.one_hot(r["e"], E).float().mean(0)
                            losses.append(args.balance * E * (frac * rl_.softmax(-1).mean(0)).sum())
                    if learn_writer:
                        with torch.no_grad():
                            ws, wref = writer_scores(W, V, r, tasks, args, gen)
                        wl = writer(r["val"], r["tag"], tasks["op"], r["k"])
                        losses.append(-(target2(ws, args, wref) * wl.log_softmax(-1)).sum(-1).mean())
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
                f"nodes {n_act}, real expert calls {calls}, " + ", ".join(f"{k} {v:.4f}" for k, v in stats.items()))
        if step % args.eval_every == 0 or step == args.updates:
            with torch.no_grad():
                ev = C.evaluate(W, args, moe, writer, fixed, dev, n_act, exp, md)
                full = C.evaluate(W, args, moe, writer, fixed, dev, W.N, exp, md) if n_act < W.N else ev
                if vlearn is not None:
                    ev["v_auc_after_1_step"] = v_quality(W, V, args, moe, writer, fixed, dev, n_act, md)
            curve.append({"step": step, "nodes": n_act, "test": ev, "test_all_nodes": full, "calls": calls})
            log(f"{exp} step {step} TEST nodes {n_act}: {ev}; all {W.N} nodes: {full}")
            if curr and ev["success"] >= args.curr_success and n_act < W.N:
                n_act += 1
                log(f"curriculum: {n_act} active nodes")
    with torch.no_grad():
        final = C.evaluate(W, args, moe, writer, fixed, dev, W.N, exp, md)
    log(f"FINAL TEST all {W.N} nodes: {final}")
    return {"curve": curve, "final": final, "reached_nodes": n_act, "calls": calls,
            "first_step_all_nodes_0.9": next((c["step"] for c in curve if c["test_all_nodes"]["success"] >= 0.9), None)}


def writer_scores(W, V, r, tasks, args, gen):
    """Score of writing the step's value into each cell: vmax (V of the next state), phi (Shapley value of the new
    content), phid (Shapley gain: the new content's value minus the overwritten content's value). Returns the
    scores (R, K) and the best cell's V of the next state (R,) (None unless needed)."""
    R = r["val"].shape[0]
    K = W.K
    dev = r["val"].device
    tagw = W.n_in + r["k"]
    kn = r["k"] + 1
    out, vs = [], []
    for j in range(K):
        cell = torch.full((R,), j, dtype=torch.long, device=dev)
        if args.write_score == "vmax" or args.tau_mode == "rel":
            vs.append(C.candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"], kn, cell, tagw,
                                         r["v"][:, None], "vmax")[:, 0])
        if args.write_score == "vmax":
            out.append(vs[-1])
            continue
        # players: all cells (the overwritten content may be an input or nothing, so no argument scope)
        new = C.candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"], kn, cell, tagw,
                                 r["v"][:, None], "phi", "all", args.mask, gen, budget=args.budget)[:, 0]
        if args.write_score == "phid":
            old = C.candidate_scores(W, V, r["val"], r["tag"], tasks["op"], tasks["truth"], r["k"], cell,
                                     r["tag"][:, j], r["val"][:, j][:, None], "phi", "all", args.mask, gen,
                                     budget=args.budget)[:, 0]
            new = new - old
        out.append(new)
    # second value: the reference V for --tau_mode rel (the best cell's V of the next state)
    return torch.stack(out, 1), (torch.stack(vs, 1).max(1).values if vs else None)


def v_quality(W, V, args, moe, writer, fixed, dev, n_act, md):
    """AUC of the learned V after the first step for success, on fresh greedy-plus-exploration episodes."""
    g = torch.Generator(device=dev).manual_seed(555)
    tasks = W.tasks(1024, g, n_act)
    recs, success, fval, ftag = rollout2(W, tasks, args, moe, writer, fixed, g, **md)
    if n_act > 1:
        s = recs[1]
        v = V(s["val"], s["tag"], tasks["op"], s["k"], tasks["truth"])
    else:
        v = V(fval, ftag, tasks["op"], torch.full((1024,), n_act, dtype=torch.long, device=dev), tasks["truth"])
    return C.auc(v[success], v[~success])


# ============================================================================================ registers: V quality
def exp_vdiag(args, W, log, dev, gen):
    N = W.N
    Vs = {k: make_learned_v(k, W).to(dev) for k in ("endtd", "bn2", "goal")}
    opts = {k: torch.optim.Adam(v.parameters(), lr=args.v_lr) for k, v in Vs.items()}
    for step in range(1, args.updates + 1):
        tasks = W.tasks(args.batch, gen, N)
        states, steps, success, _ = C.noisy_rollout(W, tasks, args.eps, args.eps_w, gen)
        recs = []
        for k in range(N):
            v0, t0_, k0 = states[k]
            _, o, a = C.step_input(W, v0, t0_, tasks["op"], k0)
            recs.append({"val": v0, "tag": t0_, "k": k0, "o": o, "a": a, "v": steps[k]["v"]})
        fval, ftag, _ = states[-1]
        msg = []
        for name, Vm in Vs.items():
            loss, out = v_losses(Vm, name, W, recs, fval, ftag, tasks["op"], success, N, args.bellman)
            opts[name].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(Vm.parameters(), 1.0)
            opts[name].step()
            msg.append(f"{name} {loss.item():.4f}")
        if step % args.log_every == 0 or step == args.updates:
            log(f"vdiag step {step}: losses " + ", ".join(msg) + f"; success rate {success.float().mean().item():.3f}")
    res = {}
    with torch.no_grad():
        tg = torch.Generator(device=dev).manual_seed(99)
        tasks = W.tasks(args.test, tg, N)
        states, steps, success, _ = C.noisy_rollout(W, tasks, args.eps, args.eps_w, tg)
        op, truth = tasks["op"], tasks["truth"]
        res["success_rate"] = round(success.float().mean().item(), 4)
        for name, Vm in Vs.items():
            r = {"auc_by_step": []}
            for (val, tag, t) in states:
                v = Vm(val, tag, op, t)
                r["auc_by_step"].append(C.auc(v[success], v[~success]))
            if name != "endtd":
                lg, ok = [], []
                for k in range(N):
                    v0, t0_, k0 = states[k]
                    _, o, a = C.step_input(W, v0, t0_, op, k0)
                    lg.append(Vm.ver(o, a[:, 0], a[:, 1]).gather(1, steps[k]["v"][:, None]).squeeze(1))
                    ok.append(steps[k]["local_ok"])
                lg, ok = torch.cat(lg), torch.cat(ok)
                r["verifier_auc_write_time"] = C.auc(lg[ok], lg[~ok])
            # credit of locally right steps in failed episodes (phi of the written cell, random baseline) and the
            # localisation of the first wrong step: the step with the lowest phi in failed episodes
            sub = slice(0, min(args.test, 512))
            fail = ~success[sub]
            phis = []
            for k in range(N):
                v0, t0_, k0 = states[k][0][sub], states[k][1][sub], states[k][2][sub]
                st = steps[k]
                sc = C.candidate_scores(W, Vm, v0, t0_, op[sub], truth[sub], k0 + 1, st["c"][sub],
                                        torch.full_like(st["c"][sub], W.n_in + k), st["v"][sub][:, None], "phi", "all",
                                        "random", tg)[:, 0]
                phis.append(sc)
            phis = torch.stack(phis, 1)
            lok = torch.stack([steps[k]["local_ok"][sub] for k in range(N)], 1)
            good = fail[:, None] & lok
            r["share_positive_phi_right_steps_failed"] = round(float((phis[good] > 1e-6).float().mean()), 4) if good.any() else None
            has_bad = fail & (~lok).any(1)
            if has_bad.any():
                pick = phis[has_bad].argmin(1)
                r["lowest_phi_is_a_wrong_step"] = round(float((~lok[has_bad]).gather(1, pick[:, None]).float().mean()), 4)
            res[name] = r
            log(f"vdiag {name}: {json.dumps(r)}")
    return res


# ============================================================================================ summary / check
def summary(folder: Path):
    rows = [(p.stem, json.loads(p.read_text())) for p in sorted(folder.glob("*.json"))]
    groups = {}
    for name, r in rows:
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(r["result"])
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        if key.startswith("graph"):
            ratio = [round(r["ratio"], 3) for r in rs]
            lines.append(f"{key:50s} J/J* {sum(ratio) / len(ratio):.3f} {ratio} first>=0.95 {[r['first_step_ratio_0.95'] for r in rs]}")
        elif key.startswith("vdiag"):
            for vk in ("endtd", "bn2", "goal"):
                lines.append(f"{key:40s} {vk:6s} auc by step {[r[vk]['auc_by_step'] for r in rs][0]} verifier "
                             f"{[r[vk].get('verifier_auc_write_time') for r in rs]} lowest-phi-wrong "
                             f"{[r[vk].get('lowest_phi_is_a_wrong_step') for r in rs]}")
        else:
            fin = [r["final"]["success"] for r in rs]
            lines.append(f"{key:50s} success {sum(fin) / len(fin):.3f} {fin} nodes {[r['reached_nodes'] for r in rs]} "
                         f"first all-nodes>=0.9 {[r['first_step_all_nodes_0.9'] for r in rs]}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary.txt").write_text(text + "\n")


def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    # known graph: DP, policy evaluation, Shapley tables against brute force
    G = Graph(5, 1, 2, 4, 1, 4, 0, dev)
    assert (G.vstar >= G.vrand - 1e-6).all()
    best = torch.stack([G.qstar[t].argmax(1) for t in range(G.H)])
    Vb, _ = G.dp(best)
    assert torch.allclose(Vb, G.vstar, atol=1e-5)
    assert torch.allclose(G.prob.sum(-1), torch.ones_like(G.prob.sum(-1)), atol=1e-5)
    for base in ("zero", "random"):
        tab = G.shapley_table(G.vstar, base)
        K = G.K
        for s in (0, 5, 2 ** K - 1):
            def v(S):
                if base == "zero":
                    return float(G.vstar[1][s & S])
                fills = [m for m in range(2 ** K) if (m & S) == (s & S)]
                return float(G.vstar[1][fills].mean())
            for c in range(K):
                tot = 0.0
                for S in range(2 ** K):
                    if S >> c & 1:
                        continue
                    n = bin(S).count("1")
                    tot += math.factorial(n) * math.factorial(K - n - 1) / math.factorial(K) * (v(S | 1 << c) - v(S))
                assert abs(tot - float(tab[1, s, c])) < 1e-5, (base, s, c, tot, float(tab[1, s, c]))
    print(f"check graph: DP optimal = policy evaluation of argmax Q, probabilities sum to 1, Shapley tables = brute "
          f"force; J* {float(G.start_value(G.vstar[0])):.3f} J(uniform) {float(G.start_value(G.vrand[0])):.3f}")
    G2 = Graph(6, 0, 2, 3, 2, 4, 1, dev)
    assert torch.allclose(G2.prob.sum(-1), torch.ones_like(G2.prob.sum(-1)), atol=1e-5)
    print("check graph: two agents build")
    log = Log(None)
    for arm in ("vmax", "phi-zero", "phid-random"):
        for agents in (1, 2):
            args = parse(["--exp2", "graph", "--g_arm", arm, "--g_agents", str(agents), "--g_cells", "6",
                          "--updates", "3", "--batch", "32", "--eval_every", "2", "--tau_mode", "rel"])
            r = exp_graph(args, log, dev, gen)
            print(f"check graph {arm} agents {agents}: ratio {r['ratio']:.3f}")
    # registers
    for kind in ("bn2", "goal", "endtd"):
        W = C.World(7, 3, "chain", 3, 2, dev)
        Vm = make_learned_v(kind, W)
        tasks = W.tasks(16, gen, 3)
        args = parse([])
        moe = C.MoE(W.O + 1 + 2 * (W.P + 1), 3, W.P)
        recs, success, fval, ftag = rollout2(W, tasks, args, moe, None, None, gen, oracle_route=True, corrupt=0.3)
        loss, _ = v_losses(Vm, kind, W, recs, fval, ftag, tasks["op"], success, 3, 0.5)
        loss.backward()
        v = Vm(recs[1]["val"], recs[1]["tag"], tasks["op"], recs[1]["k"])
        assert v.shape == (16,) and torch.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    print("check: learned V's (bn2, goal, endtd) give probabilities and gradients")
    # same model: V asked of the MoE's own experts
    for kind in SAME:
        W = C.World(7, 3, "chain", 3, 2, dev)
        moe = MoE2(W, 3)
        Vm = VSame(W, moe, True, kind == "same_im")
        tasks = W.tasks(16, gen, 3)
        args = parse([])
        recs, success, fval, ftag = rollout2(W, tasks, args, moe, None, None, gen, oracle_route=True)
        lf = Vm.log_factors(recs[1]["val"], recs[1]["tag"], tasks["op"], recs[1]["k"])
        r0 = recs[0]
        want = F.logsigmoid(Vm.ver(r0["o"], r0["a"][:, 0], r0["a"][:, 1]).gather(1, r0["v"][:, None]).squeeze(1))
        assert torch.allclose(lf[:, 0], want, atol=1e-5), "node 0's factor = the verifier answer for its value"
        loss, _ = v_losses(Vm, kind, W, recs, fval, ftag, tasks["op"], success, 3, 0.5)
        loss.backward()
        assert moe.w1.grad is not None and moe.w1.grad.abs().sum() > 0, "V's losses reach the experts"
        v = Vm(fval, ftag, tasks["op"], torch.full((16,), 3, dtype=torch.long))
        assert v.shape == (16,) and torch.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    print("check: same-model V (same, same_im): factors = the experts' verifier answers, gradients reach the experts")
    # relative targets: scaling all scores by c leaves the target unchanged; range mode softens it
    a_rel, a_rng = parse(["--tau_mode", "rel"]), parse(["--tau_mode", "range"])
    sc = torch.tensor([[0.8, 0.1, 0.0]])
    assert torch.allclose(target2(sc, a_rel), target2(sc * 0.01, a_rel), atol=1e-6)
    assert target2(sc * 0.01, a_rng)[0, 0] < 0.9 < target2(sc * 0.01, a_rel)[0, 0]
    assert torch.allclose(target2(torch.zeros(1, 3), a_rel), torch.full((1, 3), 1 / 3))
    print("check: --tau_mode rel targets do not depend on the scale of V")
    for exp2, extra in (("experts", ["--V", "goal", "--score", "phi"]), ("experts", ["--V", "bn2", "--score", "vmax",
                                                                                      "--corrupt", "0.3"]),
                        ("experts", ["--V", "glob", "--corrupt", "0.3"]), ("router", ["--V", "bn2"]),
                        ("write", ["--V", "goal", "--write_score", "phid"]), ("write", ["--V", "bn2", "--write_score", "phi"]),
                        ("full", ["--V", "goal"]), ("moe", ["--V", "bn2", "--ops", "5", "--experts", "4"]),
                        ("experts", ["--arm", "rl"]), ("experts", ["--arm", "backprop"]), ("vdiag", []),
                        ("experts", ["--V", "same", "--score", "phi", "--tau_mode", "rel"]),
                        ("experts", ["--V", "same_im", "--score", "vmax", "--tau_mode", "rel", "--corrupt", "0.3"]),
                        ("moe", ["--V", "same_im", "--ops", "5", "--experts", "4", "--tau_mode", "rel"]),
                        ("full", ["--V", "same", "--score", "vmax", "--tau_mode", "rel"]),
                        ("write", ["--V", "bn2", "--write_score", "phid", "--tau_mode", "rel"]),
                        ("router", ["--V", "goal", "--tau_mode", "rel"])):
        args = parse(["--exp2", exp2, "--updates", "3", "--batch", "16", "--test", "32", "--eval_every", "2",
                      "--log_every", "1", "--nodes", "3"] + extra)
        W = C.World(args.P, args.ops, args.program, args.nodes, args.scratch, dev)
        g = torch.Generator().manual_seed(1)
        (exp_vdiag if exp2 == "vdiag" else exp_learn)(args, W, log, dev, g)
        print(f"check: {exp2} {' '.join(extra)} ran")
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp2", choices=["graph", "experts", "router", "write", "full", "moe", "vdiag"], default="graph")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/cells2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    # known graph
    p.add_argument("--g_cells", type=int, default=8)
    p.add_argument("--g_distract", type=int, default=0)
    p.add_argument("--g_targets", type=int, default=3)
    p.add_argument("--g_actions", type=int, default=6, help="actions per agent (plus a no-op)")
    p.add_argument("--g_agents", type=int, default=1)
    p.add_argument("--g_horizon", type=int, default=6)
    p.add_argument("--g_value", choices=["star", "uniform"], default="star", help="the known V: optimal or uniform policy's")
    p.add_argument("--g_noise", type=float, default=0.0, help="fixed noise added to the known V")
    p.add_argument("--g_arm", choices=["vmax", "phi-zero", "phi-random", "phid-zero", "phid-random"], default="vmax")
    # registers (names as in cells.py)
    p.add_argument("--P", type=int, default=7)
    p.add_argument("--ops", type=int, default=3)
    p.add_argument("--program", choices=["chain", "tree"], default="chain")
    p.add_argument("--nodes", type=int, default=3)
    p.add_argument("--scratch", type=int, default=2)
    p.add_argument("--experts", type=int, default=6)
    p.add_argument("--arm", choices=["score", "rl", "backprop"], default="score")
    p.add_argument("--V", choices=["glob", "loc", "endtd", "bn2", "goal", "same", "same_im"], default="goal")
    p.add_argument("--score", choices=["phi", "vmax"], default="phi")
    p.add_argument("--write_score", choices=["vmax", "phi", "phid"], default="vmax")
    p.add_argument("--players", choices=["all", "scope"], default="all")
    p.add_argument("--mask", choices=["empty", "random"], default="random")
    p.add_argument("--corrupt", type=float, default=0.0)
    p.add_argument("--bellman", type=float, default=1.0, help="weight of the Bellman consistency over steps")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--tau_mode", choices=["range", "abs", "rel"], default="range",
                   help="range: scores / max(spread, tau_floor) (part 2); rel: floor relative to the best V (part 3)")
    p.add_argument("--tau_floor", type=float, default=0.05)
    p.add_argument("--v_floor", type=float, default=1e-3, help="rel: the reference V is at least this")
    p.add_argument("--balance", type=float, default=0.01)
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--eps_w", type=float, default=0.05)
    p.add_argument("--eps_v", type=float, default=0.1)
    p.add_argument("--eps_r", type=float, default=0.1)
    p.add_argument("--eps_wr", type=float, default=0.1)
    p.add_argument("--curriculum", type=int, default=1, help="1: start with 1 active node, add one at --curr_success")
    p.add_argument("--curr_success", type=float, default=0.8)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--test", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--v_lr", type=float, default=1e-3)
    p.add_argument("--v_steps", type=int, default=4, help="V updates per learner update")
    p.add_argument("--v_buffer", type=int, default=16, help="recent batches V trains on")
    p.add_argument("--budget", type=int, default=131072, help="states per chunk when scoring candidates (GPU memory)")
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
    if not args.name:
        args.name = f"{args.exp2}_s{args.seed}"
    out = Path(args.out)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    if args.exp2 == "graph":
        res = exp_graph(args, log, dev, gen)
    else:
        W = C.World(args.P, args.ops, args.program, args.nodes, args.scratch, dev)
        res = exp_vdiag(args, W, log, dev, gen) if args.exp2 == "vdiag" else exp_learn(args, W, log, dev, gen)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": res}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
