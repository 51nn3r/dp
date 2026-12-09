"""Experiment 22 (2026-12-03): the Dreamer-trained cell system on CIFAR-10 against networks trained by gradient descent.

Cells: a feature map [batch, positions, depth] (stored as [B, C, H, W]). The system: a stem writes the first cells,
then ONE expert (a residual conv block, shared) rewrites them N times, a readout (pool + linear) answers. During
training N is drawn per batch from 0..N_max (every rewrite is the last one for some batches); the test uses N_max.
Credit:
  bptt      gradient through all rewrites (the same system trained by gradient descent)
  dreamer   the readout (one expert, its own gradient) gives the wanted final cells: a step along its derivative of
            size beta times the cells' own size; the last rewrite learns towards its own output plus that wanted change (the expert's own
            gradient, nothing flows between rewrites or into the stem from later rewrites); with N = 0 the stem is the
            last expert and learns the same way; --prop tp: the wanted state is also carried back to every rewrite
            and to the stem through the Dreamer's learned inverse of a rewrite (the author's disputes);
            --prop jac: carried back by the derivative of one rewrite (= the gradient in target form, a reference);
            --prop dream: the Dreamer with gradient hints: a learned D(x, v, g) gives the wanted change of a
            rewrite's input; it sees the input x, the wanted output change v and a hint g = this one rewrite's
            derivative applied to v (--hint 0: g = 0, as for a non-differentiable expert); D learns that
            f(x + u) - f(x) should be v for its answer u, with u small (--lam); nothing ties u to g; training only;
            --check c (my addition, forward runs only): a proposed input change is run through the rewrite and kept
            only if the output moves towards v (cosine > c), scaled by the best factor in [0, 1] (no overshoot)
References trained by gradient descent: resnet (the same block, untied: N_max blocks, N_max times the parameters),
cnn (plain conv net with about the system's parameters), vit (a small vision transformer).
Data: CIFAR-10 binary version (data_batch_1..5.bin, test_batch.bin: 1 label byte + 3072 image bytes per record)
read with plain file reads (no pickle); sizes and class counts are checked.
Also reported: peak GPU memory, seconds, and the test accuracy at other numbers of rewrites (0, N/2, N, 2N).
  python3 cells_cifar.py --data DIR --method dreamer --nmax 8
  python3 cells_cifar.py --fake 1 ...          random images, to check the code paths in seconds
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

MEAN = torch.tensor([0.4914, 0.4822, 0.4465])[:, None, None]
STD = torch.tensor([0.2470, 0.2435, 0.2616])[:, None, None]


def load(data, fake, device):
    if fake:
        g = torch.Generator().manual_seed(0)
        xs = torch.randint(0, 256, (2048, 3, 32, 32), generator=g, dtype=torch.uint8)
        ys = torch.randint(0, 10, (2048,), generator=g)
        return xs.to(device), ys.to(device), xs[:512].to(device), ys[:512].to(device)

    def read(names, per_class):
        xs, ys = [], []
        for n in names:
            blob = Path(data, n).read_bytes()
            if len(blob) != 10000 * 3073:
                raise SystemExit(f"{n}: {len(blob)} bytes, expected {10000 * 3073}")
            raw = torch.frombuffer(bytearray(blob), dtype=torch.uint8).view(-1, 3073)
            ys.append(raw[:, 0].long())
            xs.append(raw[:, 1:].view(-1, 3, 32, 32))
        x, y = torch.cat(xs), torch.cat(ys)
        if torch.bincount(y, minlength=10).tolist() != [per_class] * 10:
            raise SystemExit(f"unexpected class counts {torch.bincount(y).tolist()}")
        return x.to(device), y.to(device)
    xtr, ytr = read([f"data_batch_{i}.bin" for i in range(1, 6)], 5000)
    xte, yte = read(["test_batch.bin"], 1000)
    return xtr, ytr, xte, yte


def prep(x, train, gen):
    x = (x.float() / 255 - MEAN.to(x.device)) / STD.to(x.device)
    if train:                                                     # random crop (pad 4) and flip, vectorised
        B, dev = x.shape[0], x.device
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i = torch.randint(0, 9, (B,), generator=gen).to(dev)
        j = torch.randint(0, 9, (B,), generator=gen).to(dev)
        flip = (torch.rand(B, generator=gen) < 0.5).to(dev)
        ar = torch.arange(32, device=dev)
        cols = torch.where(flip[:, None], 31 - ar[None], ar[None]) + j[:, None]
        rows = ar[None] + i[:, None]
        x = x[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
              rows[:, None, :, None], cols[:, None, None, :]]
    return x


class Block(nn.Module):
    """The expert: one residual rewrite of the cells (conv - norm - gelu - conv - norm, plus the input)."""

    def __init__(self, c):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c)
        self.c2, self.n2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c)

    def forward(self, h):
        return F.gelu(h + self.n2(self.c2(F.gelu(self.n1(self.c1(h))))))


class Stem(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv, self.norm = nn.Conv2d(3, c, 3, padding=1, bias=False), nn.GroupNorm(8, c)
        self.down = nn.Conv2d(c, c, 2, stride=2, bias=False)         # 32x32 -> 16x16 cells

    def forward(self, x):
        return F.gelu(self.down(F.gelu(self.norm(self.conv(x)))))


class Readout(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm, self.out = nn.GroupNorm(8, c), nn.Linear(c, 10)

    def forward(self, h):
        return self.out(self.norm(h).mean((2, 3)))


class DreamConv(nn.Module):
    """D(x, v, g): the wanted change of a rewrite's input. Works in units of v's size; answer 0 at first."""

    def __init__(self, c, form="free"):
        super().__init__()
        self.form = form
        self.inp, self.body = nn.Conv2d(3 * c + 2, c, 1), Block(c)
        self.out = nn.Conv2d(c, c if form == "free" else 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, 0.0 if form == "free" else -4.0)

    def forward(self, x, v, g, flag):
        s = v.flatten(1).norm(dim=1)[:, None, None, None] / v[0].numel() ** 0.5 + 1e-8
        f = torch.full_like(x[:, :1], float(flag))
        gn = g.flatten(1).norm(dim=1)[:, None, None, None] / g[0].numel() ** 0.5     # the hint: its direction (in
        r = torch.log((gn + 1e-12) / s).clamp(-10, 10) * (gn > 0)                    # v's units) and its size
        h = self.inp(torch.cat([x / (x.std() + 1e-8), v / s, g / (gn + 1e-12), f, r.expand_as(f)], 1))
        if self.form == "free":
            return torch.nan_to_num(self.out(self.body(h)) * s)
        w = F.softplus(self.out(self.body(h)))              # mix: per cell, weights >= 0 of the hint's direction and v
        return torch.nan_to_num(w[:, :1] * g / (gn + 1e-12) * s + w[:, 1:] * v)


class ResNet(nn.Module):
    """Reference: the same stem, N_max untied blocks, the same readout."""

    def __init__(self, c, n):
        super().__init__()
        self.stem, self.blocks, self.read = Stem(c), nn.ModuleList(Block(c) for _ in range(n)), Readout(c)

    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        return self.read(h)


class CNN(nn.Module):
    """Reference: a plain conv net (three stages, pooling), width chosen to match a parameter count."""

    def __init__(self, w):
        super().__init__()
        def stage(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(math.gcd(8, b), b), nn.GELU(),
                                 nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(math.gcd(8, b), b), nn.GELU())
        self.f = nn.Sequential(stage(3, w), nn.MaxPool2d(2), stage(w, 2 * w), nn.MaxPool2d(2), stage(2 * w, 4 * w))
        self.out = nn.Linear(4 * w, 10)

    def forward(self, x):
        return self.out(self.f(x).mean((2, 3)))


class ViT(nn.Module):
    """Reference: patches of 4x4, a small encoder, mean pooling."""

    def __init__(self, d, layers):
        super().__init__()
        self.patch = nn.Conv2d(3, d, 4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, 10)

    def forward(self, x):
        h = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        return self.out(self.norm(self.enc(h)).mean(1))


def n_params(*mods):
    return sum(p.numel() for m in mods for p in m.parameters())


def run(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device(a.device)
    xtr, ytr, xte, yte = load(a.data, a.fake, dev)
    c = a.width
    if a.method in ("bptt", "dreamer"):
        stem, block, read = Stem(c).to(dev), Block(c).to(dev), Readout(c).to(dev)
        mods = [stem, block, read]
    elif a.method == "resnet":
        mods = [ResNet(c, a.nmax).to(dev)]
    elif a.method == "cnn":
        mods = [CNN(a.cnn_w).to(dev)]
    else:
        mods = [ViT(a.vit_d, a.vit_layers).to(dev)]
    params = n_params(*mods)
    opt = torch.optim.AdamW([p for m in mods for p in m.parameters()], lr=a.lr, weight_decay=5e-4)
    steps = a.epochs * (xtr.shape[0] // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)

    def system(x, n):
        h = stem(x)
        for _ in range(n):
            h = block(h)
        return read(h)

    def predict(x, n=None):
        if a.method in ("bptt", "dreamer"):
            return system(x, a.nmax if n is None else n)
        return mods[0](x)

    def evaluate(n=None):
        for m in mods:
            m.eval()
        right = 0
        with torch.no_grad():
            for i in range(0, xte.shape[0], 1000):
                right += int((predict(prep(xte[i:i + 1000], False, gen), n).argmax(-1) == yte[i:i + 1000]).sum())
        for m in mods:
            m.train()
        return round(right / xte.shape[0], 4)

    if a.method == "dreamer" and a.prop == "tp":
        inv = Block(c).to(dev)                                    # the Dreamer's inverse of one rewrite
        iopt = torch.optim.AdamW(inv.parameters(), lr=a.lr, weight_decay=5e-4)
    if a.method == "dreamer" and a.prop == "dream":
        inv = DreamConv(c, a.dform).to(dev)
        iopt = torch.optim.AdamW(inv.parameters(), lr=a.lr, weight_decay=5e-4)
    diag = {}

    def wanted_end(h, y):
        h = h.clone().requires_grad_()
        g, = torch.autograd.grad(F.cross_entropy(read(h), y), h)
        if a.size == "raw":                                     # the readout's gradient as is (with --beta 1 and the
            return (h - a.beta * 0.5 * h.shape[0] * g).detach()   # exact direction back: the gradient itself)
        size = h.detach().flatten(1).norm(dim=1)[:, None, None, None]
        if a.norm == "batch":
            g = g / (g.flatten(1).norm(dim=1).mean() + 1e-12) * size
        else:
            g = g / (g.flatten(1).norm(dim=1)[:, None, None, None] + 1e-12) * size
        return (h - a.beta * g).detach()

    def checked(x, u, v, y, stats):
        """Forward check of a proposed input change u (y = the rewrite's output at x, v = its wanted change)."""
        with torch.no_grad():
            d = (block(x + u) - y).flatten(1)
            dv, dd, vv = (d * v.flatten(1)).sum(1), (d * d).sum(1), (v.flatten(1) ** 2).sum(1)
            ok = (dv / (dd.sqrt() * vv.sqrt() + 1e-12) > a.check) & torch.isfinite(d).all(1)
            c = (dv / dd.clamp_min(1e-12)).clamp(0, 1) * ok
            stats.append((float(ok.float().mean()), float(c.sum() / ok.sum().clamp_min(1))))
        return torch.nan_to_num(u) * torch.nan_to_num(c).view(-1, *[1] * (u.dim() - 1))

    def dreamer_tp(x, y):
        """The author's model with disputes: the wanted state goes back through the Dreamer's inverse of a rewrite
        (learned from forward runs only) to every rewrite and to the stem; each learns towards its wanted output."""
        n = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen))
        with torch.no_grad():
            hs = [stem(x)]
            for _ in range(n):
                hs.append(block(hs[-1]))
        ce = F.cross_entropy(read(hs[-1]), y)
        wants = [None] * (n + 1)
        wants[n] = wanted_end(hs[-1], y)
        seen = []                                                   # dream: (x, v, g, f(x)) per rewrite
        stats = []
        for t in range(n, 0, -1):
            v_ = (wants[t] - hs[t]).detach()
            if a.prop == "tp":
                with torch.no_grad():
                    d_out = v_.flatten(1).norm(dim=1)[:, None, None, None]
                    step_ = inv(wants[t]) - inv(hs[t])
                    step_ = step_ / (step_.flatten(1).norm(dim=1)[:, None, None, None] + 1e-12) * d_out
            else:
                if a.prop == "jac" or a.hint:                       # this one rewrite's derivative applied to v
                    x_ = hs[t - 1].clone().requires_grad_()
                    g_, = torch.autograd.grad(block(x_), x_, grad_outputs=v_)
                    g_ = g_.detach()
                else:
                    g_ = torch.zeros_like(v_)
                if a.prop == "jac":
                    step_ = g_
                else:
                    seen.append((hs[t - 1], v_, g_, hs[t]))
                    with torch.no_grad():
                        step_ = inv(hs[t - 1], v_, g_, a.hint)
                    if step <= a.dwarm:                               # D learns first, its answers unused
                        step_ = torch.zeros_like(step_)
                if a.check > -1:
                    step_ = checked(hs[t - 1], step_.detach(), v_, hs[t], stats)
            wants[t - 1] = hs[t - 1] + a.decay * step_.detach()
        loss = ce
        for t in range(1, n + 1):
            out = block(hs[t - 1])
            loss = loss + F.mse_loss(out, (out + wants[t] - hs[t]).detach(), reduction="sum") / x.shape[0]
        s0 = stem(x)
        loss = loss + F.mse_loss(s0, (s0 + wants[0] - hs[0]).detach(), reduction="sum") / x.shape[0]
        if stats:
            diag["kept"] = round(sum(z[0] for z in stats) / len(stats), 3)
            diag["factor"] = round(sum(z[1] for z in stats) / len(stats), 3)
        if n > 0 and a.prop == "dream":                             # D: f(x + u) - f(x) should be v, u small
            if 0 < a.dsub < len(seen):                              # D learns at a few random rewrites (memory)
                pick = torch.randperm(len(seen), generator=gen)[:a.dsub].tolist()
                seen = [seen[i] for i in pick]
            x0, v, g, y0 = (torch.cat(z) for z in zip(*seen))
            u = inv(x0, v, g, a.hint)
            vv = (v ** 2).sum().clamp_min(1e-12)                   # all v can be 0 (every proposal refused)
            il = ((block(x0 + u) - y0 - v) ** 2).sum() / vv
            dl = il + a.lam * (u ** 2).sum() / vv
            if torch.isfinite(dl):
                iopt.zero_grad(set_to_none=True)
                dl.backward(inputs=list(inv.parameters()))
                iopt.step()
            with torch.no_grad():
                diag["dream_err"] = round(float(il), 4)
                diag["hint_err"] = round(float(((block(x0 + g) - y0 - v) ** 2).sum() / vv), 4) if a.hint else None
                diag["cos_u_g"] = round(float(F.cosine_similarity(u.flatten(1), g.flatten(1), dim=1).mean()), 3) \
                    if a.hint else None
                diag["u_over_v"] = round(float(u.flatten(1).norm(dim=1).mean() / v.flatten(1).norm(dim=1).mean()), 3)
        elif n > 0 and a.prop == "tp":                              # the inverse learns from forward runs only
            t_ = int(torch.randint(0, n, (1,), generator=gen))
            x_in = hs[t_] + a.sigma * hs[t_].std() * torch.randn_like(hs[t_])
            with torch.no_grad():
                y_out = block(x_in)
            il = ((inv(y_out) - x_in) ** 2).mean() / (x_in ** 2).mean()
            iopt.zero_grad(set_to_none=True)
            il.backward()
            iopt.step()
        return loss, ce

    t0, curve, step = time.time(), [], 0
    for ep in range(a.epochs):
        perm = torch.randperm(xtr.shape[0], generator=gen).to(dev)
        for i in range(0, xtr.shape[0] - a.batch + 1, a.batch):
            idx = perm[i:i + a.batch]
            x, y = prep(xtr[idx], True, gen), ytr[idx]
            if a.method == "dreamer" and a.prop in ("tp", "jac", "dream"):
                loss, ce = dreamer_tp(x, y)
            elif a.method == "dreamer":
                n = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen))
                with torch.no_grad():
                    h = stem(x)
                    for _ in range(max(0, n - 1)):
                        h = block(h)
                    prev = h                                    # the last expert's input (the stem's input if n = 0)
                last_out = block(prev) if n > 0 else stem(x)   # the last expert, with its own graph
                hn = last_out.detach().requires_grad_()
                ce = F.cross_entropy(read(hn), y)
                g, = torch.autograd.grad(ce, hn, retain_graph=True)
                size = hn.detach().flatten(1).norm(dim=1)[:, None, None, None]     # a step of relative size beta
                if a.norm == "batch":                           # keeps how much each image still needs
                    g = g / (g.flatten(1).norm(dim=1).mean() + 1e-12) * size
                else:                                           # every image the same step
                    g = g / (g.flatten(1).norm(dim=1)[:, None, None, None] + 1e-12) * size
                want = (hn - a.beta * g).detach()             # the wanted change, applied to the expert's own output
                loss = ce + F.mse_loss(last_out, (last_out + want - hn).detach(), reduction="sum") / x.shape[0]
            elif a.method == "bptt":
                n = int(torch.randint(a.nmin, a.nmax + 1, (1,), generator=gen)) if a.mix else a.nmax
                loss = F.cross_entropy(system(x, n), y)
            else:
                loss = F.cross_entropy(mods[0](x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        acc = evaluate()
        curve.append((ep + 1, acc))
        print(time.strftime("%H:%M:%S"), f"epoch {ep + 1}/{a.epochs} test {acc} loss {float(loss):.3f} "
              f"{diag} ({time.time() - t0:.0f}s)", flush=True)
    depth = {}
    if a.method in ("bptt", "dreamer"):
        depth = {n: evaluate(n) for n in sorted({0, a.nmax // 2, a.nmax, 2 * a.nmax})}
    mem = round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else None
    return {"method": a.method, "params": params, "final": curve[-1][1], "best": max(v for _, v in curve),
            "by_rewrites": depth, "peak_mem_mb": mem, "curve": curve, "seconds": round(time.time() - t0, 1),
            "config": {k: v for k, v in vars(a).items() if k != "data"}, **diag}       # the server's paths stay there


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--fake", type=int, default=0)
    ap.add_argument("--method", default="dreamer", choices=["bptt", "dreamer", "resnet", "cnn", "vit"])
    ap.add_argument("--nmax", type=int, default=8)
    ap.add_argument("--nmin", type=int, default=0, help="fewest rewrites in training")
    ap.add_argument("--prop", default="none", choices=["none", "tp", "jac", "dream"],
                    help="dreamer: none = only the last rewrite learns; tp / jac / dream = wanted states carried back")
    ap.add_argument("--hint", type=int, default=1, help="dream: 1 = D sees this rewrite's derivative applied to v")
    ap.add_argument("--lam", type=float, default=0.1, help="dream: weight of u's size in D's loss")
    ap.add_argument("--dform", default="free", choices=["free", "mix"],
                    help="dream: free = any change; mix = per cell weights >= 0 of the hint's direction and of v")
    ap.add_argument("--size", default="rel", choices=["rel", "raw"], help="dreamer with disputes: wanted change size")
    ap.add_argument("--dwarm", type=int, default=0, help="dream: updates with D learning but unused")
    ap.add_argument("--check", type=float, default=-2.0, help="dream / jac: forward check, cosine threshold (-2 = off)")
    ap.add_argument("--dsub", type=int, default=0, help="dream: rewrites D learns at per update (0 = all)")
    ap.add_argument("--decay", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--mix", type=int, default=1, help="bptt: random number of rewrites per batch like the Dreamer")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--cnn_w", type=int, default=24)
    ap.add_argument("--vit_d", type=int, default=96)
    ap.add_argument("--vit_layers", type=int, default=6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--norm", default="batch", choices=["sample", "batch"],
                    help="dreamer: the wanted change's size per image (sample) or by the batch's mean (batch)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    print("@@RESULT " + json.dumps(run(a)), flush=True)
