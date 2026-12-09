"""A plain DreamerV3 (Hafner et al. 2023) for discrete actions, written from the paper, to check that it works before
moving step by step to the thesis model (2026-12-05).

World model: RSSM, h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}]); z_t categorical (groups x classes, 1% uniform mix,
straight-through samples); prior from h_t, posterior from [h_t, embed(o_t)]; heads on [h, z]: decoder (symlog MSE),
reward (twohot over symlog bins), continue (Bernoulli). Loss: prediction + 0.5 KL(sg post || prior) + 0.1
KL(post || sg prior), each KL clipped below at 1 nat (free bits).
Actor-critic in imagination: horizon 15 from every posterior state of the batch; critic = twohot symlog value with a
slow EMA copy as regulariser; lambda-returns; returns scaled by an EMA of their 5-95 percentile range (at least 1);
actor = REINFORCE with the critic as baseline and an entropy bonus 3e-4.
Environments (in code, vectorised in torch): cartpole (reward 1 per step, up to 500 steps); grid (N x N, reward 1 only
when the goal is reached, up to t_max steps; one-hot observation); cells (the thesis cells task with frozen pretrained
experts, see CellsEnv).
  python3 dreamerv3.py --env cartpole --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- environments
class CartPole:
    """The classic control task (Barto et al. 1983, same constants as the common implementation), vectorised."""
    n_act = 2

    def __init__(self, B, device, max_steps=500):
        self.B, self.dev, self.max_steps = B, device, max_steps
        self.obs_dim = 4

    def reset_idx(self, idx):
        self.s[idx] = (torch.rand(len(idx), 4, device=self.dev) - 0.5) * 0.1
        self.t[idx] = 0

    def reset(self):
        self.s = torch.zeros(self.B, 4, device=self.dev)
        self.t = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.reset_idx(torch.arange(self.B, device=self.dev))
        return self.s.clone()

    def step(self, a):
        x, xd, th, thd = self.s.unbind(1)
        force = (a.float() * 2 - 1) * 10.0
        ct, st = torch.cos(th), torch.sin(th)
        temp = (force + 0.05 * thd ** 2 * st) / 1.1
        tha = (9.8 * st - ct * temp) / (0.5 * (4.0 / 3.0 - 0.1 * ct ** 2 / 1.1))
        xa = temp - 0.05 * tha * ct / 1.1
        x, xd, th, thd = x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha
        self.s = torch.stack([x, xd, th, thd], 1)
        self.t += 1
        fail = (x.abs() > 2.4) | (th.abs() > 12 * 2 * math.pi / 360)
        trunc = self.t >= self.max_steps
        return self.s.clone(), torch.ones(self.B, device=self.dev), fail, trunc


class GridEnv:
    """N x N grid; agent and goal at random cells; reward 1 when the agent reaches the goal; up to t_max steps."""
    n_act = 4

    def __init__(self, B, device, n=6, max_steps=20):
        self.B, self.dev, self.n, self.max_steps = B, device, n, max_steps
        self.obs_dim = 2 * n * n
        self.moves = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], device=device)

    def reset_idx(self, idx):
        c = torch.rand(len(idx), self.n * self.n, device=self.dev).argsort(1)[:, :2]
        self.agent[idx] = torch.stack([c[:, 0] // self.n, c[:, 0] % self.n], 1)
        self.goal[idx] = torch.stack([c[:, 1] // self.n, c[:, 1] % self.n], 1)
        self.t[idx] = 0

    def reset(self):
        self.agent = torch.zeros(self.B, 2, dtype=torch.long, device=self.dev)
        self.goal = torch.zeros_like(self.agent)
        self.t = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.reset_idx(torch.arange(self.B, device=self.dev))
        return self.obs()

    def obs(self):
        o = torch.zeros(self.B, 2, self.n * self.n, device=self.dev)
        ar = torch.arange(self.B, device=self.dev)
        o[ar, 0, self.agent[:, 0] * self.n + self.agent[:, 1]] = 1
        o[ar, 1, self.goal[:, 0] * self.n + self.goal[:, 1]] = 1
        return o.flatten(1)

    def step(self, a):
        self.agent = (self.agent + self.moves[a]).clamp(0, self.n - 1)
        self.t += 1
        hit = (self.agent == self.goal).all(1)
        return self.obs(), hit.float(), hit, self.t >= self.max_steps


class CellsEnv:
    """The thesis cells task with FROZEN experts and output head (step 1 of moving to the thesis model): the experts
    and the head are first trained with labels on a fixed routing (step t: expert t mod n_exp writes into cell
    1 + t mod (n_cells - 1)), then frozen. Actions: (expert, cell) or 'submit'; reward 1 if the head's digit is right
    at 'submit', nothing else; up to t_max steps. Observation: all cell tokens, flattened (input cell padded to the
    longest expression)."""

    def __init__(self, B, device, a):
        import random as _r  # local: only the cells task needs it
        from cell_dreamer import Experts, Layout, OutHead, VOCAB, tasks
        self.B, self.dev, self.a = B, device, a
        self.tasks, self.rng = tasks, _r.Random(a.seed)
        self.n_act = a.n_exp * a.n_cells + 1
        self.l_in = 4 * a.ops_max + 1
        self.lay = Layout(self.l_in, a.n_cells, a.l_cell, device)
        self.obs_dim = self.lay.n * a.cd
        g = torch.Generator().manual_seed(1234)
        self.tok = torch.randn(VOCAB, a.cd, generator=g).to(device)
        self.experts, self.head = Experts(a.cd, 4, a.n_exp, a.n_cells).to(device), OutHead(a.cd, 4, a.n_cells).to(device)
        self.pretrain()
        for p in list(self.experts.parameters()) + list(self.head.parameters()):
            p.requires_grad_(False)
        self.max_steps = a.t_max

    def batch(self, n):
        k = self.rng.randint(self.a.ops_min, self.a.ops_max)
        x, y = self.tasks(n, k, self.rng, self.dev)
        pad = torch.zeros(n, self.l_in - x.shape[1], dtype=torch.long, device=self.dev)       # PAD tokens
        return torch.cat([x, pad], 1), y

    def contents(self, x):
        return torch.cat([self.tok[x], torch.zeros(len(x), self.lay.n - self.l_in, self.a.cd, device=self.dev)], 1)

    def route(self, X):
        for t in range(self.a.pre_steps):
            e = torch.full((len(X),), t % self.a.n_exp, dtype=torch.long, device=self.dev)
            c = torch.full((len(X),), 1 + t % (self.a.n_cells - 1), dtype=torch.long, device=self.dev)
            X = self.experts.write(X, e, c, self.lay)
        return X

    def pretrain(self):
        params = list(self.experts.parameters()) + list(self.head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-4)
        for _ in range(self.a.pre_updates):
            x, y = self.batch(64)
            loss = F.cross_entropy(self.head(self.route(self.contents(x)), self.lay), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.ref = {}
        with torch.no_grad():                            # what the frozen parts give, per expression size
            for k in range(self.a.ops_min, self.a.ops_max + 1):
                x, y = self.tasks(1000, k, self.rng, self.dev)
                x = torch.cat([x, torch.zeros(1000, self.l_in - x.shape[1], dtype=torch.long, device=self.dev)], 1)
                X0 = self.contents(x)
                self.ref[f"ops{k}_submit_at_once"] = float((self.head(X0, self.lay).argmax(-1) == y).float().mean())
                self.ref[f"ops{k}_fixed_route"] = float((self.head(self.route(X0), self.lay).argmax(-1) == y).float().mean())

    def reset_idx(self, idx):
        x, y = self.batch(len(idx))
        self.X[idx], self.y[idx], self.t[idx] = self.contents(x), y, 0

    def reset(self):
        x, y = self.batch(self.B)
        self.X, self.y = self.contents(x), y
        self.t = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        return self.obs()

    def obs(self):
        return self.X.flatten(1)

    @torch.no_grad()
    def step(self, act):
        sub = (act == self.n_act - 1) | (self.t >= self.max_steps - 1)     # the last step is always 'submit'
        e, c = act // self.a.n_cells, act % self.a.n_cells
        r = torch.zeros(self.B, device=self.dev)
        if sub.any():
            r[sub] = (self.head(self.X[sub], self.lay).argmax(-1) == self.y[sub]).float()
        self.X = self.experts.write(self.X, torch.where(sub, -1, e), torch.where(sub, -1, c), self.lay)
        self.t += 1
        return self.obs(), r, sub, torch.zeros_like(sub)


# ---------------------------------------------------------------------------------------------- helpers
def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * (torch.exp(x.abs()) - 1)


class TwoHot:
    def __init__(self, device, n=255, lo=-20.0, hi=20.0):
        self.bins = torch.linspace(lo, hi, n, device=device)

    def loss(self, logits, target):
        """Cross-entropy against the twohot encoding of symlog(target)."""
        y = symlog(target).clamp(self.bins[0], self.bins[-1])
        idx = torch.searchsorted(self.bins, y.contiguous()).clamp(1, len(self.bins) - 1)
        lo, hi = self.bins[idx - 1], self.bins[idx]
        w_hi = (y - lo) / (hi - lo)
        lp = F.log_softmax(logits, -1)
        return -((1 - w_hi) * lp.gather(-1, (idx - 1)[..., None]).squeeze(-1)
                 + w_hi * lp.gather(-1, idx[..., None]).squeeze(-1))

    def mean(self, logits):
        return symexp((F.softmax(logits, -1) * self.bins).sum(-1))


def mlp(i, o, h, layers=2):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    return nn.Sequential(*mods, nn.Linear(d, o))


class WorldModel(nn.Module):
    def __init__(self, a, obs_dim, n_act):
        super().__init__()
        self.G, self.C, self.H = a.groups, a.classes, a.deter
        self.n_act = n_act
        zs = self.G * self.C
        self.enc = mlp(obs_dim, a.hidden, a.hidden)
        self.inp = nn.Sequential(nn.Linear(zs + n_act, a.hidden), nn.LayerNorm(a.hidden), nn.SiLU())
        self.gru = nn.GRUCell(a.hidden, self.H)
        self.prior = mlp(self.H, zs, a.hidden, 1)
        self.post = mlp(self.H + a.hidden, zs, a.hidden, 1)
        f = self.H + zs
        self.dec = mlp(f, obs_dim, a.hidden)
        self.rew = mlp(f, 255, a.hidden)
        self.cont = mlp(f, 1, a.hidden)
        nn.init.zeros_(self.rew[-1].weight)
        nn.init.zeros_(self.rew[-1].bias)

    def dist(self, logits):
        p = F.softmax(logits.view(*logits.shape[:-1], self.G, self.C), -1)
        return 0.99 * p + 0.01 / self.C

    def sample(self, probs):
        idx = torch.multinomial(probs.view(-1, self.C), 1).view(*probs.shape[:-1])
        oh = F.one_hot(idx, self.C).float()
        return (oh + probs - probs.detach()).flatten(-2)

    def img_step(self, h, z, a):
        h = self.gru(self.inp(torch.cat([z, F.one_hot(a, self.n_act).float()], -1)), h)
        pr = self.dist(self.prior(h))
        return h, self.sample(pr), pr

    def observe(self, obs, act, first):
        """obs (B, L, D), act (B, L) the action taken before each step, first (B, L): posterior states."""
        B, L = obs.shape[:2]
        e = self.enc(symlog(obs))
        h = torch.zeros(B, self.H, device=obs.device)
        z = torch.zeros(B, self.G * self.C, device=obs.device)
        hs, zs, posts, priors = [], [], [], []
        for t in range(L):
            keep = (1 - first[:, t].float())[:, None]
            h, z = h * keep, z * keep
            a = act[:, t] * (1 - first[:, t].long())
            h = self.gru(self.inp(torch.cat([z, F.one_hot(a, self.n_act).float() * keep], -1)), h)
            pr = self.dist(self.prior(h))
            po = self.dist(self.post(torch.cat([h, e[:, t]], -1)))
            z = self.sample(po)
            hs.append(h)
            zs.append(z)
            posts.append(po)
            priors.append(pr)
        return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(posts, 1), torch.stack(priors, 1)


def kl(p, q):
    return (p * (p.log() - q.log())).sum(-1).sum(-1)


def run(a):
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    env = CartPole(a.envs, dev) if a.env == "cartpole" else GridEnv(a.envs, dev, a.n, a.t_max) if a.env == "grid" \
        else CellsEnv(a.envs, dev, a)
    if a.env == "cells":
        print("cells reference (frozen experts):", {k: round(v, 3) for k, v in env.ref.items()}, flush=True)
    wm = WorldModel(a, env.obs_dim, env.n_act).to(dev)
    feat = a.deter + a.groups * a.classes
    actor, critic = mlp(feat, env.n_act, a.hidden), mlp(feat, 255, a.hidden)
    actor, critic = actor.to(dev), critic.to(dev)
    nn.init.zeros_(critic[-1].weight)
    nn.init.zeros_(critic[-1].bias)
    slow = mlp(feat, 255, a.hidden).to(dev)
    slow.load_state_dict(critic.state_dict())
    two = TwoHot(dev)
    opt_w = torch.optim.Adam(wm.parameters(), lr=1e-4, eps=1e-8)
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-5, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-5, eps=1e-5)
    N = a.buffer
    buf = {"obs": torch.zeros(a.envs, N, env.obs_dim, device=dev),
           "act": torch.zeros(a.envs, N, dtype=torch.long, device=dev),
           "rew": torch.zeros(a.envs, N, device=dev), "cont": torch.zeros(a.envs, N, device=dev),
           "first": torch.zeros(a.envs, N, dtype=torch.bool, device=dev)}
    obs = env.reset()
    prev_a = torch.zeros(a.envs, dtype=torch.long, device=dev)
    rew_in, cont_in = torch.zeros(a.envs, device=dev), torch.ones(a.envs, device=dev)
    first = torch.ones(a.envs, dtype=torch.bool, device=dev)
    pending = torch.zeros(a.envs, dtype=torch.bool, device=dev)       # current obs is the end of an episode
    h = torch.zeros(a.envs, a.deter, device=dev)
    z = torch.zeros(a.envs, a.groups * a.classes, device=dev)
    ep_ret = torch.zeros(a.envs, device=dev)
    done_returns, scale, diag, log, t0 = [], torch.ones((), device=dev), {}, [], time.time()
    filled, ptr = 0, 0
    for step in range(1, a.steps + 1):
        # every step writes one slot per env: obs, the action that led to it, its reward / continue, first flag
        buf["obs"][:, ptr], buf["act"][:, ptr], buf["first"][:, ptr] = obs, prev_a, first
        buf["rew"][:, ptr], buf["cont"][:, ptr] = rew_in, cont_in
        ptr, filled = (ptr + 1) % N, min(filled + 1, N)
        with torch.no_grad():                           # act with the posterior state
            keep = (~first).float()[:, None]
            h, z = h * keep, z * keep
            h = wm.gru(wm.inp(torch.cat([z, F.one_hot(prev_a, env.n_act).float() * keep], -1)), h)
            po = wm.dist(wm.post(torch.cat([h, wm.enc(symlog(obs))], -1)))
            z = wm.sample(po)
            logits = actor(torch.cat([h, z], -1))
            act = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1) if step > a.prefill else \
                torch.randint(0, env.n_act, (a.envs,), device=dev)
        nobs, r, term, trunc = env.step(act)
        end = (term | trunc) & ~pending
        ep_ret += r * (~pending).float()
        if end.any():
            idx = end.nonzero().squeeze(1)
            done_returns += ep_ret[idx].tolist()
            ep_ret[idx] = 0
        # envs whose current obs was terminal start a new episode instead of stepping
        if pending.any():
            idx = pending.nonzero().squeeze(1)
            env.reset_idx(idx)
            fresh = env.s.clone() if a.env == "cartpole" else env.obs()
            nobs[idx] = fresh[idx]
        rew_in = torch.where(pending, torch.zeros_like(r), r)
        cont_in = torch.where(pending, torch.ones_like(r), (~term).float())
        prev_a = torch.where(pending, torch.zeros_like(act), act)
        first = pending.clone()
        pending = end
        obs = nobs
        if step <= a.prefill or step % a.train_every:
            continue
        # ---------------------------------------------------------------------------- world model
        L = a.seq
        if filled < L + 1:
            continue
        starts = torch.randint(0, filled - L, (a.batch,), device=dev)
        envi = torch.randint(0, a.envs, (a.batch,), device=dev)
        base = (ptr - filled) % N
        sl = (base + starts[:, None] + torch.arange(L, device=dev)[None]) % N
        b_obs, b_act = buf["obs"][envi[:, None], sl], buf["act"][envi[:, None], sl]
        b_rew, b_cont, b_first = buf["rew"][envi[:, None], sl], buf["cont"][envi[:, None], sl], buf["first"][envi[:, None], sl].clone()
        b_first[:, 0] = True
        hs, zs, posts, priors = wm.observe(b_obs, b_act, b_first)
        f = torch.cat([hs, zs], -1)
        l_dec = ((wm.dec(f) - symlog(b_obs)) ** 2).sum(-1)
        l_rew = two.loss(wm.rew(f), b_rew)
        l_cont = F.binary_cross_entropy_with_logits(wm.cont(f).squeeze(-1), b_cont, reduction="none")
        l_dyn = kl(posts.detach(), priors).clamp(min=1.0)
        l_rep = kl(posts, priors.detach()).clamp(min=1.0)
        loss = (l_dec + l_rew + l_cont + 0.5 * l_dyn + 0.1 * l_rep).mean()
        opt_w.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1000.0)
        opt_w.step()
        # ---------------------------------------------------------------------------- imagination
        with torch.no_grad():
            h_i, z_i = hs.detach().reshape(-1, a.deter), zs.detach().reshape(-1, a.groups * a.classes)
            feats, acts = [torch.cat([h_i, z_i], -1)], []
            for _ in range(a.horizon):
                ai = torch.multinomial(F.softmax(actor(feats[-1]), -1), 1).squeeze(1)
                h_i, z_i, _ = wm.img_step(h_i, z_i, ai)
                feats.append(torch.cat([h_i, z_i], -1))
                acts.append(ai)
            F_ = torch.stack(feats)                                  # (H+1, S, feat)
            rew = two.mean(wm.rew(F_[1:]))
            cont = torch.sigmoid(wm.cont(F_[1:]).squeeze(-1)).round()
            v = two.mean(critic(F_))
            ret, nxt_v = [None] * a.horizon, v[-1]
            for t in range(a.horizon - 1, -1, -1):
                nxt_v = rew[t] + a.gamma * cont[t] * ((1 - a.lam) * v[t + 1] + a.lam * nxt_v)
                ret[t] = nxt_v
            ret = torch.stack(ret)                                   # (H, S)
            w = torch.cumprod(torch.cat([torch.ones_like(cont[:1]), cont[:-1]]), 0) * a.gamma ** 0
            lo_, hi_ = torch.quantile(ret.flatten(), 0.05), torch.quantile(ret.flatten(), 0.95)
            scale = 0.99 * scale + 0.01 * (hi_ - lo_)
            adv = (ret - v[:-1]) / torch.clamp(scale, min=1.0)
        lp_all = F.log_softmax(actor(F_[:-1]), -1)
        lp = lp_all.gather(-1, torch.stack(acts)[..., None]).squeeze(-1)
        ent = -(lp_all.exp() * lp_all).sum(-1)
        l_a = -(w * (lp * adv + a.ent * ent)).mean()
        opt_a.zero_grad(set_to_none=True)
        l_a.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 100.0)
        opt_a.step()
        cl = critic(F_[:-1])
        l_c = (w * (two.loss(cl, ret) + two.loss(cl, two.mean(slow(F_[:-1])).detach()))).mean()
        opt_c.zero_grad(set_to_none=True)
        l_c.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 100.0)
        opt_c.step()
        with torch.no_grad():
            for ps, pc in zip(slow.parameters(), critic.parameters()):
                ps.mul_(0.98).add_(0.02 * pc)
        diag = {"wm_loss": round(float(loss), 3), "dec": round(float(l_dec.mean()), 3), "kl": round(float(l_dyn.mean()), 3),
                "rew_loss": round(float(l_rew.mean()), 3), "imag_ret": round(float(ret[0].mean()), 3),
                "scale": round(float(scale), 3), "actor_ent": round(float(ent.mean()), 3)}
        if step % a.every == 0:
            recent = done_returns[-100:]
            mean_ret = sum(recent) / max(len(recent), 1)
            log.append((step, round(mean_ret, 3), len(done_returns)))
            print(time.strftime("%H:%M:%S"), f"step {step}/{a.steps} episodes {len(done_returns)} "
                  f"mean return (last 100) {mean_ret:.3f} {diag} ({time.time() - t0:.0f}s)", flush=True)
    return {"env": a.env, "reference": getattr(env, "ref", None), "curve": log, "final_mean_return": log[-1][1] if log else None, "diag": diag,
            "config": vars(a), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="cartpole", choices=["cartpole", "grid", "cells"])
    ap.add_argument("--n_exp", type=int, default=8)
    ap.add_argument("--n_cells", type=int, default=16)
    ap.add_argument("--l_cell", type=int, default=8)
    ap.add_argument("--cd", type=int, default=64, help="cells: depth of a cell token")
    ap.add_argument("--ops_min", type=int, default=1)
    ap.add_argument("--ops_max", type=int, default=2)
    ap.add_argument("--pre_steps", type=int, default=4, help="cells: writes of the fixed routing used to pretrain")
    ap.add_argument("--pre_updates", type=int, default=4000)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--t_max", type=int, default=20)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000, help="vectorised env steps")
    ap.add_argument("--prefill", type=int, default=200)
    ap.add_argument("--train_every", type=int, default=1)
    ap.add_argument("--buffer", type=int, default=20000, help="steps kept per env")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--deter", type=int, default=256)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--classes", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=3e-4)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    print("@@RESULT " + json.dumps(run(ap.parse_args())), flush=True)
