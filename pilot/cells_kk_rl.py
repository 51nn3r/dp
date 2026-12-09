"""Experiment 25 (2026-12-03): Knights and Knaves with a terminal reward only: the thesis's three regimes.

The agent (cells_kk.py's looped cell system or a transformer) answers knight / knave for every person by sampling;
the environment says only whether the whole answer is right (reward 1) or not (0). Credit for each person's decision:
  reinforce  terminal only: every decision gets the answer's advantage (reward minus the mean of the G answers sampled
             for the same puzzle, as GRPO)
  shaped     manual shaping: a designer's per-person reward (1 if that person's answer is right), same baseline
  wmq        control: the world model's probability of 'right' for the answer itself, minus its mean over the G
             answers to the same puzzle (a learned critic; no changes asked, every decision the same credit)
  wm1        the Dreamer's world model (a learned verifier: puzzle + answer -> probability that the answer is right,
             trained on the agent's own answers and rewards only) asked about one change at a time: the value of a
             decision = Q(answer) - Q(answer with that decision flipped)
  wmshap     the same world model, Shapley values over the changes (coalitions of flipped decisions; M random orders;
             players = groups of seg persons): when two decisions are wrong, flipping one alone gains nothing, both
             together do, and Shapley splits that gain between them; the value of a decision = -phi(flipping it)
Every policy explores the same way (each decision random with chance eps) and has the same entropy bonus.
Each decision then learns with its value: --update pg: a policy gradient; --update target: the Dreamer's edit is
accepted as a target (the flipped answer when the value is negative, the answer itself when positive), weighted by
the value's size, learned by the log-likelihood (no vanishing gradient for confidently wrong decisions). For the looped system trained by the Dreamer
(--actor dreamer) the readout's own gradient of that loss gives the wanted final cells (a step of beta times the
speaker cells' size for an answer with the batch's mean credit, smaller or larger with its credit) and the last
rewrite learns towards them (nothing flows between rewrites); --actor bptt / tf: gradient descent through everything.
  python3 cells_kk_rl.py --actor dreamer --credit wmshap
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import cells_kk as K


class WorldModel(nn.Module):
    """The Dreamer's model of the environment: puzzle text + an answer -> logit of 'the answer is right'."""

    def __init__(self, d, layers):
        super().__init__()
        self.emb, self.ans = K.Embed(d), nn.Embedding(2, d)
        self.blocks = nn.ModuleList(K.block(d, 4) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, 1)

    def forward(self, tok, ids, a):
        h = self.emb(tok, ids)
        add = torch.zeros_like(h)
        add[:, ::K.TOK] = self.ans(a.long())
        h = h + add
        for b in self.blocks:
            h = b(h)
        return self.out(self.norm(h).mean(1)).squeeze(-1)


def wm_prob(wm, tok, ids, a, R=1, chunk=8192):
    """The world model's probability of 'right' for answers a (B*R, N) to puzzles tok, ids (B, T), in chunks."""
    out = []
    with torch.no_grad():
        for i in range(0, a.shape[0], chunk):
            rows = torch.arange(i, min(i + chunk, a.shape[0]), device=a.device) // R
            out.append(torch.sigmoid(wm(tok[rows], ids[rows], a[i:i + chunk])))
    return torch.cat(out)


def shapley_flips(wm, tok, ids, a, M, seg, gen):
    """phi (B, N): Shapley value of flipping each decision, worth = the world model's probability of 'right'."""
    B, N = a.shape
    P = (N + seg - 1) // seg
    dev = a.device
    player = torch.arange(N, device=dev) // seg
    order = torch.rand(B, M, P, generator=gen).argsort(-1).to(dev)
    rank = order.argsort(-1)
    member = rank[:, :, None, :] < torch.arange(P + 1, device=dev)[None, None, :, None]      # (B, M, P+1, P)
    flip = member[..., player]                                                                # (B, M, P+1, N)
    aa = (a[:, None, None, :].bool() ^ flip).reshape(-1, N)
    q = wm_prob(wm, tok, ids, aa, M * (P + 1)).view(B, M, P + 1)
    gain = q[:, :, 1:] - q[:, :, :-1]                                                         # i-th player added
    phi = torch.zeros(B, P, device=dev).scatter_add_(1, order.reshape(B, M * P), gain.reshape(B, M * P)) / M
    return phi[:, player]


def run(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device(a.device)
    emb, read = K.Embed(a.d).to(dev), K.Readout(a.d, a.read).to(dev)
    if a.actor == "tf":
        blocks = nn.ModuleList(K.block(a.d, a.heads) for _ in range(a.layers)).to(dev)
        mods = [emb, blocks, read]
    else:
        blk = K.block(a.d, a.heads, a.per).to(dev)
        mods = [emb, blk, read]
    params = K.n_params(*mods)
    opt = torch.optim.AdamW([p for m in mods for p in m.parameters()], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.updates))))
    wm = WorldModel(a.wm_d, a.wm_layers).to(dev) if a.credit.startswith("wm") else None
    wopt = torch.optim.AdamW(wm.parameters(), lr=a.wm_lr, weight_decay=0.01) if wm is not None else None

    def cells(tok, ids, k):
        h = emb(tok, ids)
        if a.actor == "tf":
            for b in blocks:
                h = b(h)
        else:
            for _ in range(k):
                h = blk(h)
        return h

    egen = torch.Generator().manual_seed(12345)
    tests = {N: [t.to(dev) for t in K.puzzles(a.n_test, N, egen)] for N in range(2, 9)}

    def evaluate(k=None):
        for m in mods:
            m.eval()
        res = {}
        with torch.no_grad():
            for N, (tok, ids, ans) in tests.items():
                right = 0
                for i in range(0, a.n_test, 500):
                    pred = read(cells(tok[i:i + 500], ids[i:i + 500], a.kmax if k is None else k)) > 0
                    right += int((pred == (ans[i:i + 500] > 0.5)).all(-1).sum())
                res[N] = round(right / a.n_test, 4)
        for m in mods:
            m.train()
        return res

    t0, curve, diag, solved_avg, wm_acc = time.time(), [], {}, 0.0, 0.0
    G = a.samples
    for step in range(1, a.updates + 1):
        N = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen))
        tok, ids, truth = (t.to(dev) for t in K.puzzles(a.puzzles, N, gen))
        tok, ids, truth = tok.repeat_interleave(G, 0), ids.repeat_interleave(G, 0), truth.repeat_interleave(G, 0)
        k = int(torch.randint(a.kmin, a.kmax + 1, (1,), generator=gen)) if a.actor != "tf" else 0
        if a.actor == "dreamer":
            with torch.no_grad():
                h = emb(tok, ids)
                for _ in range(k - 1):
                    h = blk(h)
            last = blk(h) if k > 0 else emb(tok, ids)
            hn = last.detach().requires_grad_()
            logit = read(hn)
        else:
            logit = read(cells(tok, ids, k))
        with torch.no_grad():
            act = torch.bernoulli(torch.sigmoid(logit))                       # the agent's answers (B, N)
            explore = torch.rand_like(act) < a.eps                            # exploration: a random answer
            act = torch.where(explore, torch.bernoulli(torch.full_like(act, 0.5)), act)
            right = (act == truth).float()
            r = right.all(-1).float()                                         # the terminal reward
            solved_avg = 0.99 * solved_avg + 0.01 * float(r.mean())
        if wm is not None:                                                    # the world model learns from real rewards
            wl = F.binary_cross_entropy_with_logits(wm(tok, ids, act), r)
            wopt.zero_grad(set_to_none=True)
            wl.backward()
            wopt.step()
            diag["wm_loss"] = round(float(wl), 4)
        with torch.no_grad():
            if a.credit == "reinforce":
                adv = (r - r.view(-1, G).mean(1).repeat_interleave(G))[:, None].expand(-1, N)
            elif a.credit == "shaped":
                adv = right - right.view(-1, G, N).mean(1).repeat_interleave(G, 0)
            elif a.credit == "wmq":                             # the world model as a critic, no changes asked
                q = wm_prob(wm, tok, ids, act)
                adv = (q - q.view(-1, G).mean(1).repeat_interleave(G))[:, None].expand(-1, N)
            elif a.credit == "wm1":
                q0 = wm_prob(wm, tok, ids, act)
                eye = torch.eye(N, device=dev).bool()
                qf = wm_prob(wm, tok, ids, (act[:, None, :].bool() ^ eye[None]).reshape(-1, N), N).view(-1, N)
                adv = q0[:, None] - qf
            else:
                adv = -shapley_flips(wm, tok, ids, act, a.M, a.seg, gen)
            if a.credit.startswith("wm"):                                     # how often the credit's sign is right
                wrong = act != truth
                informative = adv.abs() > 1e-3
                diag["credit_sign_right"] = round(float(((adv < 0) == wrong)[informative].float().mean()), 3) \
                    if informative.any() else None
                diag["credit_informative"] = round(float(informative.float().mean()), 3)
        logp = -F.binary_cross_entropy_with_logits(logit, act, reduction="none")    # log pi(decision)
        p_ = torch.sigmoid(logit)
        entropy = -(p_ * F.logsigmoid(logit) + (1 - p_) * F.logsigmoid(-logit)).sum(-1).mean()
        if a.update == "target":                                 # accept the edit (flip) when the credit says so
            tgt = torch.where(adv >= 0, act, 1 - act)
            w = adv.abs()
            pg = (w * F.binary_cross_entropy_with_logits(logit, tgt, reduction="none")).sum(-1).mean() \
                / (w.mean() + 1e-8) / N - a.ent * entropy
        else:
            pg = -(adv * logp).sum(-1).mean() - a.ent * entropy
        if a.actor == "dreamer":
            g, = torch.autograd.grad(pg, hn, retain_graph=True)
            size = (hn.detach() if a.read == "statement" else hn.detach()[:, ::K.TOK]).flatten(1).norm(dim=1)[:, None, None]
            g = g / (g.flatten(1).norm(dim=1).mean() + 1e-12) * size        # keeps how much credit each answer has
            want = (hn - a.beta * g).detach()
            loss = pg + ((last - (last + want - hn).detach()) ** 2).flatten(1).sum(1).mean()
        else:
            loss = pg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for m in mods for p in m.parameters()], 1.0)
        opt.step()
        sched.step()
        if step % a.every == 0 or step == a.updates:
            curve.append((step, evaluate()))
            print(time.strftime("%H:%M:%S"), f"step {step}/{a.updates} solved(train) {solved_avg:.3f} "
                  f"test {curve[-1][1]} {diag} ({time.time() - t0:.0f}s)", flush=True)
    by_k = {}
    if a.actor != "tf":
        by_k = {kk: evaluate(kk) for kk in sorted({a.kmax // 2, a.kmax, 2 * a.kmax, 4 * a.kmax})}
    mem = round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else None
    return {"actor": a.actor, "credit": a.credit, "params": params,
            "wm_params": K.n_params(wm) if wm is not None else 0, "final": curve[-1][1], "by_rewrites": by_k,
            "peak_mem_mb": mem, "curve": curve, "seconds": round(time.time() - t0, 1), "config": vars(a), **diag}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", default="dreamer", choices=["dreamer", "bptt", "tf"])
    ap.add_argument("--credit", default="wmshap", choices=["reinforce", "shaped", "wmq", "wm1", "wmshap"])
    ap.add_argument("--M", type=int, default=8, help="wmshap: random orders")
    ap.add_argument("--eps", type=float, default=0.2, help="exploration: each decision random with this chance")
    ap.add_argument("--update", default="pg", choices=["pg", "target"])
    ap.add_argument("--ent", type=float, default=0.01, help="entropy bonus per decision")
    ap.add_argument("--seg", type=int, default=1, help="wmshap: persons per player")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--kmin", type=int, default=0, help="loop: fewest rewrites in training")
    ap.add_argument("--per", type=int, default=1, help="loop: transformer layers in the one expert")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--wm_d", type=int, default=64)
    ap.add_argument("--wm_layers", type=int, default=3)
    ap.add_argument("--wm_lr", type=float, default=5e-4)
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--read", default="speaker", choices=["speaker", "statement"])
    ap.add_argument("--updates", type=int, default=30000)
    ap.add_argument("--puzzles", type=int, default=64)
    ap.add_argument("--samples", type=int, default=4, help="answers sampled per puzzle (G)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    print("@@RESULT " + json.dumps(run(a)), flush=True)
