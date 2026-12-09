"""Experiment 20 (2026-12-03): the author's recursive Dreamer on continuous cells, with accepting and disputing done
at the same time instead of choosing one (the choice made the cheapest explanation win: teach only the last step).

Task: a word problem over a permutation group (S3: 6 elements, S5: 120): the input is g_1 .. g_L, the answer
g_1 g_2 ... g_L. A fixed-depth transformer has trouble with long products (S5 has no shortcut); a system that
rewrites its cells once per input can do any length.
System: cells h (S slots x d), one expert (or a mixture) applied at every step: h_t = norm(h_t-1 + f(h_t-1, x_t));
a readout gives the answer from h_L. The expert may be a black box: nothing below differentiates it from outside.
Credit:
  bptt     gradient through every step (the reference: the same system trained by gradient descent)
  dreamer  the Dreamer's wanted states, recursively from the end: the readout (one expert, its own gradient) gives
           the wanted final state; the Dreamer's inverse of the step (learned from forward runs of the expert only:
           what input gives this output) carries a wanted state back one step at a time (wanted input of step t =
           its input + inv(wanted output) - inv(output)); every step learns towards its wanted output (accepting)
           while the wanted state goes on to the step before (disputing): both at once, graded, for every step
  python3 cells_tp.py --method dreamer --group S3 --L 8
  python3 cells_tp.py --method transformer --group S3 --L 8      (reference: a transformer trained by gradient)
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- groups
def group(name):
    n = {"S3": 3, "S4": 4, "S5": 5}[name]
    perms = list(itertools.permutations(range(n)))
    index = {p: i for i, p in enumerate(perms)}
    mul = torch.tensor([[index[tuple(a[b[k]] for k in range(n))] for b in perms] for a in perms])   # (a b)(k) = a(b(k))
    return len(perms), mul


def prefixes(mul, x):
    """The label of every prefix: (B, L), column t = g_1 ... g_t+1 (manual shaping knows these)."""
    ys = [x[:, 0]]
    for t in range(1, x.shape[1]):
        ys.append(mul[ys[-1], x[:, t]])
    return torch.stack(ys, 1)


def tasks(G, mul, B, L, gen):
    x = torch.randint(0, G, (B, L), generator=gen)
    y = x[:, 0].clone()
    for t in range(1, L):
        y = mul[y, x[:, t]]
    return x, y


# ---------------------------------------------------------------------------------------------- the system
class Expert(nn.Module):
    """One step: reads the cells and the next input, writes the cells (residual, normalised)."""

    def __init__(self, G, S, d, width, quant="none"):
        super().__init__()
        self.S, self.d, self.quant = S, d, quant
        self.emb = nn.Embedding(G, d)
        self.f = nn.Sequential(nn.Linear(S * d + d, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                               nn.Linear(width, S * d))
        self.norm = nn.LayerNorm(d)

    def pre(self, h, x):
        """What the expert computes, before the write into the cells."""
        z = torch.cat([h.flatten(1), self.emb(x)], -1)
        return self.norm(h + self.f(z).view(-1, self.S, self.d))

    def forward(self, h, x):
        """--quant sign: the cells keep only the signs (a write with no derivative); st: the same with a
        straight-through derivative (gradient descent through a relaxation, the soft-writer analogue)."""
        out = self.pre(h, x)
        if self.quant == "sign":
            return torch.sign(out).detach() + 0.0 * out
        if self.quant == "st":
            return out + (torch.sign(out) - out).detach()
        return out


class Inverse(nn.Module):
    """The Dreamer's inverse of a step: from the step's output and its input token, the cells it was given."""

    def __init__(self, G, S, d, width):
        super().__init__()
        self.S, self.d = S, d
        self.emb = nn.Embedding(G, d)
        self.f = nn.Sequential(nn.Linear(S * d + d, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                               nn.Linear(width, S * d))

    def forward(self, h, x):
        return self.f(torch.cat([h.flatten(1), self.emb(x)], -1)).view(-1, self.S, self.d)


class Transformer(nn.Module):
    """Reference: an encoder over the input tokens and a class token, trained by gradient descent."""

    def __init__(self, G, d, layers, heads, L_max=256):
        super().__init__()
        self.emb = nn.Embedding(G + 1, d)
        self.pos = nn.Embedding(L_max + 1, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d, G)
        self.G = G

    def forward(self, x):
        B, L = x.shape
        tok = torch.cat([torch.full((B, 1), self.G, dtype=torch.long, device=x.device), x], 1)
        h = self.emb(tok) + self.pos(torch.arange(L + 1, device=x.device))[None]
        return self.out(self.enc(h)[:, 0])


def shapley_edits(E, R, h0, hs, want, x, y, Lb, M, gen, device, seg=1, keep=None):
    """The Dreamer's edits are the wanted changes at the outputs of steps 1..Lb; the players are segments of seg
    consecutive steps (a segment's edits go together). A coalition of players is applied while the real experts
    recompute the run (an applied edit is added to the step's recomputed output); its worth is the answer's
    log-probability at the end. Shapley values over M random orders per task (exact in expectation: efficiency holds
    per order); a player's edits are accepted (its steps learn towards them) when its Shapley value is positive.
    Returns (acceptance (B, Lb), accepted share)."""
    B = x.shape[0]
    P = (Lb + seg - 1) // seg
    player = torch.arange(Lb, device=device) // seg
    with torch.no_grad():
        deltas = [want[t] - hs[t] for t in range(1, Lb + 1)]
        order = torch.rand(B, M, P, generator=gen).argsort(-1).to(device)
        rank = order.argsort(-1)
        member = rank[:, :, None, :] <= torch.arange(P, device=device)[None, None, :, None]   # (B, M, i, player)
        K = M * P
        mem = member.reshape(B * K, P).float()
        xx, yy = x.repeat_interleave(K, 0), y.repeat_interleave(K, 0)
        h = h0.detach()[None].expand(B * K, *h0.shape)
        for t in range(1, Lb + 1):
            h = E(h, xx[:, t - 1]) + mem[:, player[t - 1], None, None] * deltas[t - 1].repeat_interleave(K, 0)
        worth = -F.cross_entropy(R(h.flatten(1)), yy, reduction="none").view(B, M, P)
        v0 = -F.cross_entropy(R(hs[-1].flatten(1)), y, reduction="none")
        before = torch.cat([v0[:, None, None].expand(B, M, 1), worth[:, :, :-1]], -1)
        phi = torch.zeros(B, P, device=device).scatter_add_(1, order.reshape(B, K), (worth - before).reshape(B, K)) / M
    if keep is not None:
        keep["phi"] = phi
    acc = (phi > 0).float()[:, player]
    return acc, round(float(acc.mean()), 3)


def n_params(*mods):
    return sum(p.numel() for m in mods for p in m.parameters())


# ---------------------------------------------------------------------------------------------- run
def run(method, group_name, L, seed, updates=3000, B=128, S=1, d=64, width=128, lr=1e-3, beta=1.0, sigma=0.1, mix=0,
        target="grad", prop="tp", quant="none", min_len=1, shap=0, seg=1, shaping="none",
        inv_steps=1, every=250, test_L=None, device="cpu", t_layers=2, t_d=64):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    G, mul = group(group_name)
    mul = mul.to(device)
    test_L = test_L or ([L, 2 * L, 4 * L] if mix else [L, 2 * L])
    if method == "transformer":
        net = Transformer(G, t_d, t_layers, 4).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        params = n_params(net)
    else:
        E = Expert(G, S, d, width, quant).to(device)
        R = nn.Linear(S * d, G).to(device)
        h0 = nn.Parameter(torch.zeros(S, d, device=device))
        opt = torch.optim.Adam(list(E.parameters()) + list(R.parameters()) + [h0], lr=lr)
        params = n_params(E, R) + h0.numel()
        if method == "dreamer":
            I = Inverse(G, S, d, width).to(device)
            iopt = torch.optim.Adam(I.parameters(), lr=lr)

    def system_out(x):
        h = h0[None].expand(x.shape[0], S, d)
        for t in range(x.shape[1]):
            h = E(h, x[:, t])
        return R(h.flatten(1))

    def evaluate():
        res = {}
        with torch.no_grad():
            for Lt in test_L:
                egen = torch.Generator().manual_seed(10_000 + Lt)
                x, y = tasks(G, mul.cpu(), 2000, Lt, egen)
                x, y = x.to(device), y.to(device)
                lg = net(x) if method == "transformer" else system_out(x)
                res[Lt] = round(float((lg.argmax(-1) == y).float().mean()), 4)
        return res

    curve, t0, diag = [], time.time(), {}
    for step in range(1, updates + 1):
        Lb = int(torch.randint(min_len, L + 1, (1,), generator=gen)) if mix else L   # --mix 1: a length min_len..L
        x, y = tasks(G, mul.cpu(), B, Lb, gen)
        x, y = x.to(device), y.to(device)
        if method == "transformer":
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        elif method == "bptt" and shaping == "prefix":         # manual shaping: every prefix's label
            yp, h, loss = prefixes(mul, x), h0[None].expand(B, S, d), 0.0
            for t in range(Lb):
                h = E(h, x[:, t])
                loss = loss + F.cross_entropy(R(h.flatten(1)), yp[:, t]) / Lb
            opt.zero_grad()
            loss.backward()
            opt.step()
        elif method == "bptt":
            loss = F.cross_entropy(system_out(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():                               # the real run (the expert only runs forward)
                hs = [h0.detach()[None].expand(B, S, d)]
                for t in range(Lb):
                    hs.append(E(hs[-1], x[:, t]))
            want = [None] * (Lb + 1)
            if shaping == "prefix":                             # manual shaping: every step's own label gives its want
                Hs = torch.stack(hs[1:], 1).clone().requires_grad_()               # (B, Lb, S, d)
                yp = prefixes(mul, x)
                lr_ = F.cross_entropy(R(Hs.flatten(2)).flatten(0, 1), yp.flatten())
                gh, = torch.autograd.grad(lr_, Hs, retain_graph=True)
                g_ = gh / (gh.flatten(2).norm(dim=2)[:, :, None, None] + 1e-12) * (S * d) ** 0.5
                for t in range(1, Lb + 1):
                    want[t] = (hs[t] - beta * g_[:, t - 1]).detach()
                want[0] = hs[0]
            else:
                hL = hs[-1].clone().requires_grad_()           # the readout: its own gradient gives the wanted end
                lr_ = F.cross_entropy(R(hL.flatten(1)), y)
                gh, = torch.autograd.grad(lr_, hL, retain_graph=True)
                g_ = gh * B                                     # per task
                if target == "norm":                           # a step of fixed size beta (per cell element) along it
                    g_ = g_ / (g_.flatten(1).norm(dim=1)[:, None, None] + 1e-12) * (S * d) ** 0.5
                want[Lb] = (hs[-1] - beta * g_).detach()        # wanted final cells
            with torch.no_grad():                               # wanted states, recursively back (difference form)
                for t in range(Lb, 0, -1):
                    if shaping == "prefix":
                        break
                    if prop == "none":                          # only the last step learns (the floor)
                        want[t - 1] = hs[t - 1]
                    else:
                        step_ = I(want[t], x[:, t - 1]) - I(hs[t], x[:, t - 1])
                        if prop == "tpnorm":                    # the inverse's direction, the later step's size kept
                            size = (want[t] - hs[t]).flatten(1).norm(dim=1)[:, None, None]
                            step_ = step_ / (step_.flatten(1).norm(dim=1)[:, None, None] + 1e-12) * size
                        want[t - 1] = hs[t - 1] + step_
                dev_ = [round(float((want[t] - hs[t]).flatten(1).norm(dim=1).mean()), 4) for t in range(Lb + 1)]
            accept = torch.ones(B, Lb, device=device)
            if shap and (prop != "none" or shaping == "prefix") and Lb > 1:      # Shapley over the Dreamer's edits
                accept, diag["accepted_share"] = shapley_edits(E, R, h0, hs, want, x, y, Lb, shap, gen, device, seg)
            loss = lr_
            for t in range(1, Lb + 1):                          # every step towards its wanted output, at its input
                pre = E.pre(hs[t - 1], x[:, t - 1])           # the wanted change, applied to the expert's own output
                err = ((pre - (pre + want[t] - hs[t]).detach()) ** 2).flatten(1).sum(1)
                loss = loss + (accept[:, t - 1] * err).sum() / B
            g0 = (want[0] - h0[None]).mean(0)                  # the start cells too
            opt.zero_grad()
            loss.backward()
            h0.grad = -g0 if h0.grad is None else h0.grad - g0
            opt.step()
            for _ in range(inv_steps):                          # the Dreamer's inverse: forward runs of the expert only
                t_ = torch.randint(0, Lb, (B,), generator=gen).to(device)
                hin = torch.stack(hs[:-1], 1)[torch.arange(B), t_]
                xin = x[torch.arange(B), t_]
                noisy = hin + sigma * torch.randn_like(hin)
                with torch.no_grad():
                    out = E(noisy, xin)
                il = F.mse_loss(I(out, xin), noisy)
                iopt.zero_grad()
                il.backward()
                iopt.step()
            diag["inv_loss"] = round(float(il), 4)
            diag["target_dev_first_last"] = (dev_[0], dev_[-1])
        if step % every == 0 or step == updates:
            curve.append((step, evaluate()))
            print(time.strftime("%H:%M:%S"), f"step {step}/{updates} test {curve[-1][1]} {diag}", flush=True)
    return {"method": method, "group": group_name, "L": L, "seed": seed, "params": params, "final": curve[-1][1],
            "curve": curve, "seconds": round(time.time() - t0, 1), **diag}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="dreamer", choices=["bptt", "dreamer", "transformer"])
    ap.add_argument("--group", default="S3")
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--inv_steps", type=int, default=1)
    ap.add_argument("--S", type=int, default=1)
    ap.add_argument("--mix", type=int, default=0, help="1: each batch has a random length 1..L (test also at 2L, 4L)")
    ap.add_argument("--target", default="grad", choices=["grad", "norm"])
    ap.add_argument("--prop", default="tp", choices=["tp", "none", "tpnorm"])
    ap.add_argument("--quant", default="none", choices=["none", "sign", "st"])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--min_len", type=int, default=1, help="--mix 1: lengths min_len..L")
    ap.add_argument("--shap", type=int, default=0, help="Shapley over the Dreamer's edits: random orders per task")
    ap.add_argument("--seg", type=int, default=1, help="Shapley players: segments of this many steps")
    ap.add_argument("--shaping", default="none", choices=["none", "prefix"],
                    help="prefix: manual shaping, every prefix's label gives its step a target")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--t_layers", type=int, default=2)
    ap.add_argument("--t_d", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    r = run(a.method, a.group, a.L, a.seed, updates=a.updates, beta=a.beta, sigma=a.sigma, inv_steps=a.inv_steps,
            S=a.S, d=a.d, t_layers=a.t_layers, t_d=a.t_d, device=a.device, mix=a.mix, target=a.target, prop=a.prop,
            quant=a.quant, width=a.width, min_len=a.min_len, shap=a.shap, seg=a.seg, shaping=a.shaping, lr=a.lr)
    print("@@RESULT " + json.dumps(r), flush=True)
