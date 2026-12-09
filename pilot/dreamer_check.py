"""Sanity check of the Dreamer part of the thesis model (2026-12-04): the same world model (cell_dreamer.WorldModel:
encoder with latent tokens, path history, decoder, transition, heads) and the same actor / critic in imagination,
on a standard small environment instead of cells and experts.

Environment: an empty N x N grid; the agent and the goal start at random cells; actions up / down / left / right;
reward 1 when the agent reaches the goal (the episode ends), nothing else; at most t_max steps. Observation: N*N
tokens (empty / agent / goal), fixed random embeddings. The world model's 'outcome' head predicts here whether the
episode ended in a state, its 'reward' head the reward of arriving in it.
Modes (--mode): dreamer; true_sim (imagination runs the real grid: isolates the world model); model_free (actor-critic on
real episodes); the success of a random policy is printed for reference.
  python3 dreamer_check.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from cell_dreamer import Layout, Reader, WorldModel


class Grid:
    MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])

    def __init__(self, n, device):
        self.n, self.dev = n, device
        self.moves = self.MOVES.to(device)

    def reset(self, B):
        cells = torch.rand(B, self.n * self.n, device=self.dev).argsort(1)[:, :2]
        self.agent = torch.stack([cells[:, 0] // self.n, cells[:, 0] % self.n], 1)
        self.goal = torch.stack([cells[:, 1] // self.n, cells[:, 1] % self.n], 1)
        return self.obs()

    def obs(self):
        B = self.agent.shape[0]
        g = torch.zeros(B, self.n * self.n, dtype=torch.long, device=self.dev)
        ar = torch.arange(B, device=self.dev)
        g[ar, self.goal[:, 0] * self.n + self.goal[:, 1]] = 2
        g[ar, self.agent[:, 0] * self.n + self.agent[:, 1]] = 1
        return g

    def step(self, act):
        self.agent = (self.agent + self.moves[act]).clamp(0, self.n - 1)
        done = (self.agent == self.goal).all(1)
        return self.obs(), done.float(), done

    def optimal(self):
        return (self.agent - self.goal).abs().sum(1)


def run(a):
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    a.n_exp, a.n_cells = 4, 1                      # actions = moves; one 'cell' holds the whole grid
    wm = WorldModel(a).to(dev)
    actor, critic = Reader(a.d, a.heads, 4).to(dev), Reader(a.d, a.heads, 1).to(dev)
    emb = torch.randn(3, a.d, generator=torch.Generator().manual_seed(1234)).to(dev)
    lay = Layout(a.n * a.n, 1, 0, dev)
    opt_w = torch.optim.AdamW(wm.parameters(), lr=a.lr, weight_decay=0.0)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=0.0)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=a.lr, weight_decay=0.0)
    env = Grid(a.n, dev)
    T = a.t_max
    zero_cell = lambda B: torch.zeros(B, T, dtype=torch.long, device=dev)

    @torch.no_grad()
    def collect(B, greedy=False, random_policy=False):
        X = emb[env.reset(B)]
        opt_len = env.optimal().float()
        pos, goal = [env.agent.clone()], env.goal.clone()
        Xs, acts = [X], torch.zeros(B, T, dtype=torch.long, device=dev)
        rew, done_at = torch.zeros(B, T, device=dev), torch.full((B,), T, dtype=torch.long, device=dev)
        pm = torch.zeros(B, T, dtype=torch.bool, device=dev)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        for t in range(T):
            if random_policy:
                act = torch.randint(0, 4, (B,), device=dev)
            else:
                z = wm.encode(X, lay)
                lo = actor(z, wm.path_tokens(acts, zero_cell(B)), pm)
                act = lo.argmax(-1) if greedy else torch.multinomial(F.softmax(lo, -1), 1).squeeze(1)
            acts[:, t] = torch.where(alive, act, acts[:, t])
            pm[:, t] = alive
            obs, r, d = env.step(act)
            X = torch.where(alive[:, None, None], emb[obs], X)
            rew[:, t] = r * alive.float()
            pos.append(torch.where(alive[:, None], env.agent, pos[-1]))
            done_at = torch.where(alive & d, torch.full_like(done_at, t + 1), done_at)
            alive = alive & ~d
            Xs.append(X)
        return {"X": torch.stack(Xs, 1), "acts": acts, "rew": rew, "done_at": done_at, "pm": pm, "opt": opt_len,
                "pos": torch.stack(pos, 1), "goal": goal}

    def slot(pm, t):
        return pm & (torch.arange(T, device=dev)[None] < t[:, None])

    def wm_step(ep):
        B = ep["X"].shape[0]
        last = ep["done_at"]                                     # states 0..last
        valid = torch.arange(T + 1, device=dev)[None] <= last[:, None]
        bi, ti = valid.nonzero(as_tuple=True)
        Xv = ep["X"][bi, ti]
        pmv = slot(ep["pm"][bi], ti)
        ptv = wm.path_tokens(ep["acts"][bi], zero_cell(len(bi)))
        z = wm.encode(Xv, lay)
        l_rec = ((wm.decode(z, lay) - Xv) ** 2).mean() / (Xv.pow(2).mean() + 1e-6)
        idx = torch.full(valid.shape, -1, dtype=torch.long, device=dev)
        idx[bi, ti] = torch.arange(len(bi), device=dev)
        w = ti < last[bi]
        nxt = idx[bi[w], ti[w] + 1]
        zp = wm.step(z[w], ptv[w], pmv[w], ep["acts"][bi[w], ti[w]], torch.zeros_like(ti[w]), ti[w])
        l_tr = ((zp - z[nxt].detach()) ** 2).mean()
        arrived = ti >= 1
        r_tgt = torch.where(arrived, ep["rew"][bi, (ti - 1).clamp(min=0)], torch.zeros_like(ti, dtype=torch.float))
        d_tgt = ((ti == last[bi]) & (last[bi] < T + 0) & (ep["rew"][bi, (ti - 1).clamp(min=0)] > 0)).float()
        l_rw = ((wm.reward(z, ptv, pmv).squeeze(-1) - r_tgt) ** 2).mean()
        l_dn = F.binary_cross_entropy_with_logits(wm.outcome(z, ptv, pmv).squeeze(-1), d_tgt)
        loss = l_rec + l_tr + l_rw + l_dn
        opt_w.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt_w.step()
        return {"wm_rec": round(float(l_rec.detach()), 4), "wm_trans": round(float(l_tr.detach()), 4),
                "wm_reward_mse": round(float(l_rw.detach()), 5), "wm_done_bce": round(float(l_dn.detach()), 4)}

    def imagine(ep):
        last = ep["done_at"]
        valid = (torch.arange(T + 1, device=dev)[None] < last[:, None]) & (torch.arange(T + 1, device=dev)[None] < T)
        bi, ti = valid.nonzero(as_tuple=True)
        if len(bi) > a.starts:                                   # a random subset of real states as starts
            keep = torch.randperm(len(bi), device=dev)[:a.starts]
            bi, ti = bi[keep], ti[keep]
        with torch.no_grad():
            z = wm.encode(ep["X"][bi, ti], lay)
            acts, pm, step = ep["acts"][bi].clone(), slot(ep["pm"][bi], ti), ti.clone()
            p, g, ended = ep["pos"][bi, ti].clone(), ep["goal"][bi], torch.zeros(len(bi), device=dev)
            traj = []
            for h in range(a.H):
                pt = wm.path_tokens(acts, zero_cell(len(bi)))
                act = torch.multinomial(F.softmax(actor(z, pt, pm), -1), 1).squeeze(1)
                traj.append({"z": z, "acts": acts.clone(), "pm": pm.clone(), "act": act})
                s = step.clamp(max=T - 1)
                rows = torch.arange(len(bi), device=dev)
                if a.mode == "true_sim":                          # the real grid instead of the world model
                    p = (p + env.moves[act]).clamp(0, a.n - 1)
                    hit = (p == g).all(1).float() * (1 - ended)
                    ended = torch.maximum(ended, hit)
                    gr = torch.zeros(len(bi), a.n * a.n, dtype=torch.long, device=dev)
                    gr[rows, g[:, 0] * a.n + g[:, 1]] = 2
                    gr[rows, p[:, 0] * a.n + p[:, 1]] = 1
                    zn = wm.encode(emb[gr], lay)
                    acts[rows, s], pm[rows, s] = act, True
                    r, cont = hit, 1 - ended
                else:
                    zn = wm.step(z, pt, pm, act, torch.zeros_like(act), s)
                    acts[rows, s], pm[rows, s] = act, True
                    pt2 = wm.path_tokens(acts, zero_cell(len(bi)))
                    r = wm.reward(zn, pt2, pm).squeeze(-1)
                    cont = 1 - torch.sigmoid(wm.outcome(zn, pt2, pm).squeeze(-1))
                cont = torch.where(step + 1 >= T, torch.zeros_like(cont), cont)
                traj[-1]["r"], traj[-1]["c"] = r, cont
                z, step = zn, step + 1
            last_s = {"z": z, "acts": acts, "pm": pm}
        allz = torch.cat([s["z"] for s in traj] + [last_s["z"]])
        allpt = wm.path_tokens(torch.cat([s["acts"] for s in traj] + [last_s["acts"]]),
                               zero_cell(len(allz))).detach()
        allpm = torch.cat([s["pm"] for s in traj] + [last_s["pm"]])
        U = critic(allz, allpt, allpm).squeeze(-1).view(a.H + 1, -1)
        Ud = U.detach()
        nxt, tg, weight, w = Ud[a.H], [None] * a.H, [None] * a.H, torch.ones(len(bi), device=dev)
        for h in range(a.H - 1, -1, -1):
            s = traj[h]
            tg[h] = s["r"] + a.gamma * s["c"] * ((1 - a.lam) * Ud[h + 1] + a.lam * nxt)
            nxt = tg[h]
        for h in range(a.H):
            weight[h] = w
            w = w * traj[h]["c"]
        tg, weight = torch.stack(tg), torch.stack(weight)
        l_c = (weight * (U[:a.H] - tg) ** 2).mean()
        opt_c.zero_grad(set_to_none=True)
        l_c.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_c.step()
        n = a.H * len(bi)
        lp_all = F.log_softmax(actor(allz[:n], allpt[:n], allpm[:n]).view(a.H, len(bi), -1), -1)
        lp = lp_all.gather(-1, torch.stack([s["act"] for s in traj])[..., None]).squeeze(-1)
        ent = -(lp_all.exp() * lp_all).sum(-1)
        l_a = -(weight * (lp * (tg - Ud[:a.H]) + a.ent * ent)).mean()
        opt_a.zero_grad(set_to_none=True)
        l_a.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt_a.step()
        return {"critic_loss": round(float(l_c), 5), "imag_return": round(float(tg[0].mean()), 4),
                "actor_entropy": round(float(ent.mean()), 3)}

    def model_free(ep):
        """Actor-critic on the real episodes (no imagination): Monte-Carlo returns, critic as baseline."""
        last = ep["done_at"]
        valid = (torch.arange(T, device=dev)[None] < last[:, None])
        bi, ti = valid.nonzero(as_tuple=True)
        with torch.no_grad():
            z = wm.encode(ep["X"][bi, ti], lay)
            disc = a.gamma ** (last[bi] - 1 - ti).float()
            G = ep["rew"].sum(1)[bi] * disc
        pt = wm.path_tokens(ep["acts"][bi], zero_cell(len(bi))).detach()
        pmv = slot(ep["pm"][bi], ti)
        U = critic(z, pt, pmv).squeeze(-1)
        l_c = ((U - G) ** 2).mean()
        opt_c.zero_grad(set_to_none=True)
        l_c.backward()
        opt_c.step()
        lp_all = F.log_softmax(actor(z, pt, pmv), -1)
        lp = lp_all.gather(1, ep["acts"][bi, ti][:, None]).squeeze(1)
        ent = -(lp_all.exp() * lp_all).sum(-1)
        l_a = -(lp * (G - U.detach()) + a.ent * ent).mean()
        opt_a.zero_grad(set_to_none=True)
        l_a.backward()
        opt_a.step()
        return {"critic_loss": round(float(l_c), 5), "actor_entropy": round(float(ent.mean()), 3)}

    def evaluate():
        ep = collect(a.n_test, greedy=True)
        ok = ep["done_at"] <= T
        ok = ep["rew"].sum(1) > 0
        steps = ep["done_at"].float()
        return {"success": round(float(ok.float().mean()), 4),
                "steps_over_optimal": round(float((steps[ok] / ep["opt"][ok].clamp(min=1)).mean()), 3) if ok.any() else None}

    rnd = collect(a.n_test, random_policy=True)
    random_success = round(float((rnd["rew"].sum(1) > 0).float().mean()), 4)
    print(f"random policy success {random_success}", flush=True)
    replay, curve, diag, t0, solved = [], [], {}, time.time(), 0.0
    for u in range(1, a.updates + 1):
        ep = collect(a.batch)
        solved = 0.99 * solved + 0.01 * float((ep["rew"].sum(1) > 0).float().mean())
        replay = (replay + [ep])[-a.replay:]
        diag.update(wm_step(ep))
        if len(replay) > 1:
            wm_step(replay[int(torch.randint(0, len(replay) - 1, (1,)))])
        diag.update(model_free(ep) if a.mode == "model_free" else imagine(ep))
        if u % a.every == 0 or u == a.updates:
            curve.append((u, evaluate()))
            print(time.strftime("%H:%M:%S"), f"update {u}/{a.updates} success(train) {solved:.3f} test {curve[-1][1]} "
                  f"{diag} ({time.time() - t0:.0f}s)", flush=True)
    return {"random_success": random_success, "final": curve[-1][1], "curve": curve, "diag": diag,
            "config": vars(a), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dreamer", choices=["dreamer", "true_sim", "model_free"],
                    help="dreamer: imagination with the world model; true_sim: imagination with the real grid (checks the "
                         "actor / critic); model_free: actor-critic on real episodes only")
    ap.add_argument("--n", type=int, default=6, help="grid side")
    ap.add_argument("--t_max", type=int, default=20)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--k_lat", type=int, default=100)
    ap.add_argument("--wm_blocks", type=int, default=2)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--starts", type=int, default=256, help="real states imagination starts from per update")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--replay", type=int, default=4)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    print("@@RESULT " + json.dumps(run(ap.parse_args())), flush=True)
