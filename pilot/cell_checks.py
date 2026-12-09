"""Checks of the parts of the thesis model (cell_dreamer.py), one at a time, bottom-up (2026-12-04).

  head_sup    output head alone reads the cells (input cell + empty cells), trained with labels: can it compute at all?
  head_rl     the same, trained as in the model: policy gradient on the 0/1 reward (baseline = batch mean, or the
              mean of --G answers to the same task)
  route_sup   experts + output head with a FIXED routing (step t: expert t mod n_exp writes into cell 1 + t mod
              (n_cells - 1)), everything trained by backpropagation with labels: can the cell machinery compute?
  route_rl    the same fixed routing, trained by policy gradient on the 0/1 reward through the whole computation
  stack_sup   a plain chain of --steps blocks with their own weights; every block rewrites all tokens (input + cells)
              at once, then the output head; labels
--mod 0 (default): the answer is the exact integer; the digit head gives sign + --L digits at once (one query token
  each, least significant first; accuracy = all exact); --reg 1: one real number, MSE in symlog space, accuracy =
  the rounded number. --mod 10: every operation modulo 10, the head gives one digit (or, --reg 1, a number 0..9).
--noise 1: the empty cells start with random vectors instead of zeros (what a random actor leaves behind).
  python3 cell_checks.py --check head_sup --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from cell_dreamer import Addr, Experts, Layout, OutHead, VOCAB, block, tasks


class NumHead(torch.nn.Module):
    """'submit' for exact integers: [sign query, L digit queries] + all cells -> one block -> 10 logits per query."""

    def __init__(self, d, heads, n_cells, L):
        super().__init__()
        self.addr, self.q = Addr(d, n_cells), torch.nn.Parameter(torch.randn(1, L + 1, d) * 0.02)
        self.blk, self.norm, self.out = block(d, heads), torch.nn.LayerNorm(d), torch.nn.Linear(d, 10)

    def forward(self, X, lay):
        n = self.q.shape[1]
        h = torch.cat([self.q.expand(X.shape[0], -1, -1), X + self.addr(lay)], 1)
        return self.out(self.norm(self.blk(h)[:, :n]))                  # (B, L + 1, 10)


def run(a):
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)
    g = torch.Generator().manual_seed(1234)
    tok = torch.randn(VOCAB, a.d, generator=g).to(dev)                  # the same fixed text embedding as the model
    if a.mod == 0 and a.check.endswith("rl"):
        raise SystemExit("rl checks need --mod 10")
    if a.mod == 0 and not a.reg:
        head = NumHead(a.d, a.heads, a.n_cells, a.L)
    else:
        head = OutHead(a.d, a.heads, a.n_cells)
        if a.reg:
            head.out = torch.nn.Linear(a.d, 1)
    head = head.to(dev)
    pw = 10 ** torch.arange(a.L, device=dev)

    def digits(y):                                                     # (B,) -> (B, L + 1): sign, digits
        return torch.cat([(y < 0).long()[:, None], (y.abs()[:, None] // pw) % 10], 1)

    def symlog(v):
        return torch.sign(v) * torch.log1p(v.abs())
    mods = [head]
    experts = stack = None
    if a.check.startswith("route"):
        experts = Experts(a.d, a.heads, a.n_exp, a.n_cells).to(dev)
        mods.append(experts)
    if a.check == "stack_sup":
        stack = torch.nn.ModuleList(block(a.d, a.heads) for _ in range(a.steps)).to(dev)
        s_addr = Addr(a.d, a.n_cells).to(dev)
        mods += [stack, s_addr]

    def predict(lo):
        if a.mod:
            return lo[:, 0].round().clamp(0, a.mod - 1).long() if a.reg else lo.argmax(-1)
        if a.reg:
            p = lo[:, 0].double()
            return (torch.sign(p) * torch.expm1(p.abs())).round().long()
        dg = lo.argmax(-1)
        return (dg[:, 1:] * pw).sum(1) * (1 - 2 * dg[:, 0])

    def sup_loss(lo, y):
        if a.reg:
            return F.mse_loss(lo[:, 0], symlog(y.float()) if a.mod == 0 else y.float())
        if a.mod:
            return F.cross_entropy(lo, y)
        return F.cross_entropy(lo.flatten(0, 1), digits(y).flatten())
    params = [p for m in mods for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    trng = random.Random(12345)
    tests = {n: tasks(a.n_test, n, trng, dev, a.mod) for n in a.test_ops}

    def forward(x):
        B = x.shape[0]
        lay = Layout(x.shape[1], a.n_cells, a.l_cell, dev)
        rest = torch.randn(B, lay.n - lay.l_in, a.d, device=dev) if a.noise else torch.zeros(B, lay.n - lay.l_in, a.d,
                                                                                               device=dev)
        X = torch.cat([tok[x], rest], 1)
        if experts is not None:
            for t in range(a.steps):
                e = torch.full((B,), t % a.n_exp, dtype=torch.long, device=dev)
                c = torch.full((B,), 1 + t % (a.n_cells - 1), dtype=torch.long, device=dev)
                X = experts.write(X, e, c, lay)
        if stack is not None:
            h = X + s_addr(lay)
            for blk in stack:
                h = blk(h)
            X = h - s_addr(lay)
        return head(X, lay)

    curve, t0, solved = [], time.time(), 0.0
    for u in range(1, a.updates + 1):
        x, y = tasks(a.batch, rng.randint(a.ops_min, a.ops_max), rng, dev, a.mod)
        if a.check.endswith("rl") and a.G > 1:                 # G answers per task, baseline = the group's mean
            x, y = x.repeat_interleave(a.G, 0), y.repeat_interleave(a.G, 0)
        lo = forward(x)
        if a.check.endswith("sup"):
            loss = sup_loss(lo, y)
            solved = 0.99 * solved + 0.01 * float((predict(lo) == y).float().mean())
        else:
            lp = F.log_softmax(lo, -1)
            ans = torch.multinomial(lp.exp().detach(), 1).squeeze(1)
            r = (ans == y).float()
            ent = -(lp.exp() * lp).sum(-1).mean()
            base = r.view(-1, a.G).mean(1).repeat_interleave(a.G) if a.G > 1 else r.mean()
            loss = -((r - base) * lp.gather(1, ans[:, None]).squeeze(1)).mean() - a.ent * ent
            solved = 0.99 * solved + 0.01 * float(r.mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if u % a.every == 0 or u == a.updates:
            for m in mods:
                m.eval()
            with torch.no_grad():
                res = {}
                for n, (xt, yt) in tests.items():
                    pred = torch.cat([predict(forward(xt[i:i + 250])) for i in range(0, len(xt), 250)])
                    res[n] = round(float((pred == yt).float().mean()), 4)
                    res[f"{n}_distinct"] = int(pred.unique().numel())
            for m in mods:
                m.train()
            curve.append((u, res))
            print(time.strftime("%H:%M:%S"), f"update {u}/{a.updates} solved(train) {solved:.3f} test {res} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return {"check": a.check, "final": curve[-1][1], "curve": curve, "config": vars(a),
            "params": sum(p.numel() for p in params), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="head_sup", choices=["head_sup", "head_rl", "route_sup", "route_rl", "stack_sup"])
    ap.add_argument("--reg", type=int, default=0)
    ap.add_argument("--mod", type=int, default=0, help="0: exact integer answers; 10: every operation modulo 10")
    ap.add_argument("--L", type=int, default=12, help="mod 0: digits of the answer")
    ap.add_argument("--noise", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8, help="route: fixed writes before the answer")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n_exp", type=int, default=8)
    ap.add_argument("--n_cells", type=int, default=16)
    ap.add_argument("--l_cell", type=int, default=8)
    ap.add_argument("--ops_min", type=int, default=1)
    ap.add_argument("--ops_max", type=int, default=6)
    ap.add_argument("--test_ops", type=lambda s: [int(v) for v in s.split(",")], default=list(range(1, 11)))
    ap.add_argument("--updates", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--G", type=int, default=1, help="rl: answers per task (group baseline when > 1)")
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="")
    print("@@RESULT " + json.dumps(run(ap.parse_args())), flush=True)
