"""Arithmetic with final-answer supervision (backprop only): a plain Transformer vs cells written by experts with a
fixed routing (2026-12-05). Training settings follow the author's ablations (dp/outer/arith): PyTorch default init,
Post-LN, GELU, eps 1e-5, dropout 0.1, learned token + position embeddings with LayerNorm, AdamW(lr 3e-4, wd 0.01),
linear warmup 500, clip 1, AMP, curriculum.

  --arm tf     CLS + expression -> --layers blocks -> tanh pooler on CLS -> output
  --arm rec    one expert (one block) writes --layers times: step t into cell 1 + t mod (n_cells - 1)
  --arm multi  --layers experts with their own weights, step t: expert t into cell 1 + t mod (n_cells - 1)
  cells: the expert reads all cells (+ cell/position address) and its change is added to the target cell only;
  readout = [query] + all cells -> one block -> tanh pooler on the query -> output.
  --out mod10_ce    every operation mod 10, 10 classes, cross-entropy
        scalar_mse  exact integer, one number z, MSE(z, y / 10), answer round(10 z)
        bin_bce | bin_mse | bin_hybrid   exact integer, sign + magnitude bits (least significant first); bits above
                    9^(n_ops+1) are masked; BCE on bits, MSE of the soft-decoded number / 9^(n_ops+1), or both
Curriculum: start at --ops_min; raise the ceiling after --patience evaluations in a row with accuracy >= --promote
on every size up to the ceiling and 300/300 on the table of all one-operation expressions.
Log: one line every --eval_every steps.
  python3 arith_cells.py --arm multi --out bin_hybrid --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUS, LP, RP, CLS, VOCAB = 11, 14, 15, 16, 32


# ---------------------------------------------------------------------------------------------- task
def gen_expr(n_ops, rng, mod=0):
    if n_ops == 0:
        d = rng.randrange(10)
        return [d + 1], d
    k = rng.randrange(n_ops)
    lt, lv = gen_expr(k, rng, mod)
    rt, rv = gen_expr(n_ops - 1 - k, rng, mod)
    op = rng.randrange(3)
    v = lv + rv if op == 0 else lv - rv if op == 1 else lv * rv
    return [LP] + lt + [PLUS + op] + rt + [RP], v % mod if mod else v


def tasks(B, n_ops, rng, device, mod=0):
    xs, ys = zip(*(gen_expr(n_ops, rng, mod) for _ in range(B)))
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


def one_op_table(device, mod=0):
    xs, ys = [], []
    for op in range(3):
        for a in range(10):
            for b in range(10):
                v = a + b if op == 0 else a - b if op == 1 else a * b
                xs.append([LP, a + 1, PLUS + op, b + 1, RP])
                ys.append(v % mod if mod else v)
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


def n_bits(n_ops):
    return (9 ** (n_ops + 1)).bit_length()


# ---------------------------------------------------------------------------------------------- networks
def block(a):
    return nn.TransformerEncoderLayer(a.d, a.heads, 4 * a.d, dropout=a.dropout, activation="gelu", batch_first=True,
                                      norm_first=False, layer_norm_eps=1e-5)


class Model(nn.Module):
    def __init__(self, a, n_out):
        super().__init__()
        self.a = a
        self.tok, self.pos = nn.Embedding(VOCAB, a.d), nn.Embedding(512, a.d)
        self.norm, self.drop = nn.LayerNorm(a.d, eps=1e-5), nn.Dropout(a.dropout)
        n_blocks = 1 if a.arm == "rec" else a.layers
        self.blocks = nn.ModuleList(block(a) for _ in range(n_blocks))
        if a.arm != "tf":
            self.cell, self.cpos = nn.Embedding(a.n_cells, a.d), nn.Embedding(512, a.d)     # address of a token
            self.q, self.head_blk = nn.Parameter(torch.randn(1, 1, a.d) * 0.02), block(a)
        self.pooler, self.out = nn.Linear(a.d, a.d), nn.Linear(a.d, n_out)

    def embed(self, x):
        return self.drop(self.norm(self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))))

    def forward(self, x):
        a, B = self.a, x.shape[0]
        if a.arm == "tf":
            h = self.embed(torch.cat([torch.full((B, 1), CLS, dtype=x.dtype, device=x.device), x], 1))
            for blk in self.blocks:
                h = blk(h)
            r = h[:, 0]
        else:
            dev, L = x.device, x.shape[1]
            cell_of = torch.cat([torch.zeros(L, dtype=torch.long), torch.arange(1, a.n_cells).repeat_interleave(
                a.l_cell)]).to(dev)
            pos_of = torch.cat([torch.arange(L), torch.arange(a.l_cell).repeat(a.n_cells - 1)]).to(dev)
            addr = (self.cell(cell_of) + self.cpos(pos_of))[None]
            X = torch.cat([self.embed(x), torch.zeros(B, len(cell_of) - L, a.d, device=dev)], 1)
            for t in range(a.layers):
                blk = self.blocks[0 if a.arm == "rec" else t]
                h = X + addr
                tgt = (cell_of == 1 + t % (a.n_cells - 1))[None, :, None]
                X = X + torch.where(tgt, blk(h) - h, torch.zeros_like(h))
            r = self.head_blk(torch.cat([self.q.expand(B, -1, -1), X + addr], 1))[:, 0]
        return self.out(self.drop(torch.tanh(self.pooler(r))))


# ---------------------------------------------------------------------------------------------- outputs
class Output:
    def __init__(self, a, dev):
        self.a, self.mod = a, 10 if a.out == "mod10_ce" else 0
        self.bits = n_bits(max(a.ops_max, *a.test_ops))
        assert self.bits <= 62
        self.n_out = 10 if a.out == "mod10_ce" else 1 if a.out == "scalar_mse" else 1 + self.bits
        self.w = 2 ** torch.arange(self.bits, device=dev)

    def loss(self, z, y, n_ops):
        a, z = self.a, z.float()
        if a.out == "mod10_ce":
            return F.cross_entropy(z, y), {}
        if a.out == "scalar_mse":
            return F.mse_loss(z[:, 0], y.float() / 10), {}
        k = n_bits(n_ops)
        z, w = z[:, :k + 1], self.w[:k]
        tgt = torch.cat([(y < 0).float()[:, None], ((y.abs()[:, None] & w) != 0).float()], 1)
        bce = F.binary_cross_entropy_with_logits(z, tgt)
        p, scale = z.sigmoid(), float(9 ** (n_ops + 1))
        num = F.mse_loss((1 - 2 * p[:, 0]) * (p[:, 1:] * (w.float() / scale)).sum(-1), y.float() / scale)
        loss = bce if a.out == "bin_bce" else num if a.out == "bin_mse" else bce + num
        return loss, {"bce": float(bce), "num": float(num)}

    def decode(self, z, n_ops):
        a = self.a
        if a.out == "mod10_ce":
            return z.argmax(-1)
        if a.out == "scalar_mse":
            return (z[:, 0].double() * 10).round().long()
        k = n_bits(n_ops)
        b = z[:, :k + 1] >= 0
        m = (b[:, 1:].long() * self.w[:k]).sum(-1)
        return torch.where(b[:, 0], -m, m)


# ---------------------------------------------------------------------------------------------- run
def run(a):
    torch.manual_seed(a.seed)
    rng, dev = random.Random(a.seed), torch.device(a.device)
    o = Output(a, dev)
    model = Model(a, o.n_out).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    amp = a.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    vrng = random.Random(12345)
    sizes = sorted(set(range(a.ops_min, a.ops_max + 1)) | set(a.test_ops))
    val = {n: tasks(a.n_test, n, vrng, dev, o.mod) for n in sizes}
    table = one_op_table(dev, o.mod)

    def evaluate(x, y, n):
        model.eval()
        with torch.no_grad():
            pred = torch.cat([o.decode(model(x[i:i + 500]).float(), n) for i in range(0, len(x), 500)])
        model.train()
        return int((pred == y).sum())

    ceil, streak, t0, curve, promos = a.ops_min if a.curriculum else a.ops_max, 0, time.time(), [], []
    acc_tr = n_tr = 0
    sums = {}
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / max(1, a.warmup))
        n = rng.randint(a.ops_min, ceil)
        x, y = tasks(a.batch, n, rng, dev, o.mod)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            z = model(x)
        loss, parts = o.loss(z, y, n)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt)
        scaler.update()
        acc_tr += int((o.decode(z.detach().float(), n) == y).sum())
        n_tr += len(y)
        for k, v in {"loss": float(loss), **parts}.items():
            sums[k] = sums.get(k, 0.0) + v
        if step % a.eval_every and step != a.steps:
            continue
        shown = sizes if step == a.steps else list(range(a.ops_min, a.ops_max + 1))
        acc = {m: round(evaluate(*val[m], m) / a.n_test, 4) for m in shown}
        tab = evaluate(*table, 1)
        mastered = all(acc[m] >= a.promote for m in range(a.ops_min, ceil + 1)) and tab == 300
        streak = streak + 1 if mastered else 0
        rec = {"step": step, "ceil": ceil, "train": round(acc_tr / n_tr, 4), "acc": acc, "table": tab,
               **{k: round(v / a.eval_every, 5) for k, v in sums.items()}, "s": round(time.time() - t0)}
        curve.append(rec)
        print(f"step {step} ceil {ceil} train {rec['train']:.3f} acc " + " ".join(f"{m}:{acc[m]:.3f}" for m in shown)
              + f" table {tab}/300 " + " ".join(f"{k} {rec[k]:.4g}" for k in sums) + f" ({rec['s']}s)", flush=True)
        if a.curriculum and streak >= a.patience and ceil < a.ops_max:
            ceil, streak = ceil + 1, 0
            promos.append(step)
        acc_tr = n_tr = 0
        sums = {}
    return {"final": curve[-1], "promotions": promos, "curve": curve, "config": vars(a),
            "params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="tf", choices=["tf", "rec", "multi"])
    ap.add_argument("--out", default="bin_hybrid", choices=["mod10_ce", "scalar_mse", "bin_bce", "bin_mse",
                                                             "bin_hybrid"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=6, help="tf: blocks; rec/multi: writes")
    ap.add_argument("--n_cells", type=int, default=16)
    ap.add_argument("--l_cell", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--curriculum", type=int, default=1)
    ap.add_argument("--promote", type=float, default=0.99)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--ops_min", type=int, default=1)
    ap.add_argument("--ops_max", type=int, default=6)
    ap.add_argument("--test_ops", type=lambda s: [int(v) for v in s.split(",")], default=list(range(1, 11)))
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    print("@@RESULT " + json.dumps(run(ap.parse_args())), flush=True)
