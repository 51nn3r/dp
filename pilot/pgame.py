"""Parts chosen at once (2026-12-01, cells part 5): which credit should each part get, with an exact, an imagined or
a noisy critic. Hypotheses and criteria: NOTES_cells5.md.

m parts each pick a value in 0..A-1 at the same time (one pass that writes m cells). The parts are split into
groups (a fixed split per seed; --seeds runs in one job); each episode draws every group's target in 0..A-1, and the
episode succeeds iff every group's values sum to its target modulo A (a group of one: the part has its own right
value; larger groups: the parts must agree with each other). Each part sees its group's target: the policy is a table
of logits per part and target value (a contextual policy: one lucky episode teaches one case only; with a single fixed
instance even REINFORCE solves the game, because Adam turns one success into a large step).
Credit of part i for each candidate value c; v(S) = P(success | parts in S as played, the others drawn from the
policy). In exact mode all four per-part credits are unbiased for the part's advantage Q_i(c) - J; they differ in
variance (marg: none) and in which states the critic is asked about.
  joint  REINFORCE with the batch-mean baseline: one shared scalar for all parts, the sampled values only
  cf     v(others as played, i = c): the counterfactual with the others fixed (= vmax of the cells experiments)
  marg   v(others drawn, i = c): the part's expected value (asks the critic about the most masked states)
  shap   Shapley value of part i = c over coalitions of the others (absent parts drawn from the policy: the
         self baseline of counterfactual Shapley credit, Li, Lee, Bareinboim 2026)
  banz   Banzhaf value (every coalition weighted equally)
Critic (--critic):
  exact  v(S) by convolution over the policy (an ideal critic)
  sM     M completions drawn from the policy, shared by all coalitions: imagination with the policy itself
  nX     exact times log-normal noise of scale X times the share of drawn parts (a learned critic is worse on
         states far from its data, i.e. with more parts unknown)
Update (--update): pg = all-action policy gradient sum_c score(c) grad pi_i(c) with Adam; ce = cross-entropy towards
softmax of range-normalised scores (the rule of the cells experiments; rows without spread are skipped).
Metric: the policy's exact success J; first update with J >= 0.9.
  python pgame.py --check            CPU, seconds: tables against brute force, unbiasedness, every arm runs
  python pgame.py --summary DIR       tables (pg_* jobs)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from refine import Log, code_version


def group_sizes(struct: str, m: int):
    if struct == "g1":
        return [1] * m
    if struct == "g2":
        return [2] * (m // 2)
    if struct == "g4":
        return [4] * (m // 4)
    if struct == "gm":
        return [m]
    if struct == "mix":
        return {4: [1, 1, 2], 8: [1, 1, 2, 4]}[m]
    raise SystemExit(f"unknown structure {struct}")


class Game:
    def __init__(self, struct: str, m: int, A: int, seed: int, dev):
        sizes = group_sizes(struct, m)
        if sum(sizes) != m:
            raise SystemExit(f"{struct} does not fit m = {m}")
        g = torch.Generator().manual_seed(3000 + seed)
        gid = torch.cat([torch.full((s,), j, dtype=torch.long) for j, s in enumerate(sizes)])
        self.gid = gid[torch.randperm(m, generator=g)].to(dev)                  # part -> group
        self.G, self.m, self.A, self.dev = len(sizes), m, A, dev
        self.gone = F.one_hot(self.gid, self.G).bool()                          # (m, G)
        masks = torch.arange(2 ** m, device=dev)
        self.bits = ((masks[:, None] >> torch.arange(m, device=dev)) & 1).bool()   # (Mm, m): part kept as played
        self.size = self.bits.sum(1)
        ar = torch.arange(A, device=dev)
        self.cidx = (ar[:, None] - ar[None, :]) % A                             # [k, x] -> (k - x) mod A
        self.w_shap = torch.tensor([math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
                                    for s in range(m)], device=dev)

    def conv(self, p, q):
        """Distribution of the sum mod A of two independent values: (..., A) x (..., A) -> (..., A)."""
        return (p[..., None, :] * q[..., self.cidx]).sum(-1)

    def success(self, a, target):
        """a (..., m), target (..., G) -> (...,) bool."""
        s = torch.einsum("...m,mg->...g", a.float(), self.gone.float()).round().long() % self.A
        return (s == target).all(-1)

    def policy(self, theta, target):
        """theta (m, A ctx, A), target (B, G) -> logits (B, m, A): part i sees its group's target."""
        ctx = target[:, self.gid]                                               # (B, m)
        return theta[torch.arange(self.m, device=self.dev)[None], ctx]

    def exact_J(self, theta):
        """Exact success over targets drawn uniformly (groups are independent given their targets)."""
        pi = theta.softmax(-1)                                                  # (m, ctx, A)
        J = torch.ones((), device=self.dev)
        for g in range(self.G):
            tot = None
            for j in (self.gid == g).nonzero().squeeze(1).tolist():
                tot = pi[j] if tot is None else self.conv(tot, pi[j])           # (ctx, A)
            J = J * tot.diagonal().mean()                                       # P(sum = target), target uniform
        return J

    def exact_table(self, pi, a, target):
        """pi (B, m, A) (each row's policy), a (B, m), target (B, G) -> with_i (Mm, B, m, A) = v(M + {i}, i = c)
        (used for M without i) and without (Mm, B) = v(M); parts outside the coalition are drawn from pi."""
        Mm, m, A = self.bits.shape[0], self.m, self.A
        B = a.shape[0]
        oh = F.one_hot(a, A).float()
        D = torch.where(self.bits[:, None, :, None], oh[None], pi[None])        # (Mm, B, m, A)
        Pg = []
        excl = torch.zeros(Mm, B, m, A, device=self.dev)
        cand = torch.arange(A, device=self.dev)
        for g in range(self.G):
            mem = (self.gid == g).nonzero().squeeze(1).tolist()
            tot = None
            for j in mem:
                tot = D[:, :, j] if tot is None else self.conv(tot, D[:, :, j])
            Pg.append(tot.gather(-1, target[:, g][None, :, None].expand(Mm, B, 1)).squeeze(-1))
            idx = ((target[:, g][:, None] - cand[None]) % A)[None].expand(Mm, B, A)   # i = c works iff rest = t - c
            for i in mem:
                rest = None
                for j in mem:
                    if j != i:
                        rest = D[:, :, j] if rest is None else self.conv(rest, D[:, :, j])
                if rest is None:                                                # group of one: the others sum to 0
                    rest = torch.zeros(Mm, B, A, device=self.dev)
                    rest[..., 0] = 1
                excl[:, :, i] = rest.gather(-1, idx)
        Pg = torch.stack(Pg, -1)                                                # (Mm, B, G)
        other = torch.where(self.gone[None, None], torch.ones_like(Pg)[:, :, None, :], Pg[:, :, None, :]).prod(-1)
        return excl * other[..., None], Pg.prod(-1)

    def sampled_table(self, pi, a, target, M, gen):
        """The same from M completions drawn from pi, shared by all coalitions (common random numbers)."""
        m, A = self.m, self.A
        B = a.shape[0]
        Z = torch.multinomial(pi.reshape(B * m, A), M, replacement=True, generator=gen).view(B, m, M).permute(2, 0, 1)
        y = torch.where(self.bits[:, None, None, :], a[None, None], Z[None])       # (Mm, M, B, m)
        gf = self.gone.float()
        S = torch.einsum("xkbm,mg->xkbg", y.float(), gf).round().long()           # group sums
        sat = (S % A) == target                                                    # (Mm, M, B, G)
        without = sat.all(-1).float().mean(1)
        other = torch.where(self.gone, True, sat[..., None, :]).all(-1)             # (Mm, M, B, m)
        base = (torch.einsum("xkbg,mg->xkbm", S.float(), gf).round().long() - y) % A   # group sum without i
        ok = ((base[..., None] + torch.arange(A, device=self.dev)) % A) == target[:, self.gid][..., None]
        with_i = (ok & other[..., None]).float().mean(1)                            # (Mm, B, m, A)
        return with_i, without

    def scores(self, kind, with_i, without):
        """-> (B, m, A) credit of each part for each candidate value."""
        m = self.m
        if kind == "cf":
            full = 2 ** m - 1
            idx = full ^ (1 << torch.arange(m, device=self.dev))                 # all the others as played
            return with_i[idx, :, torch.arange(m, device=self.dev)].permute(1, 0, 2)
        if kind == "marg":
            return with_i[0]
        out = (~self.bits).float()                                                # (Mm, m): coalitions without i
        w = self.w_shap[self.size.clamp(max=m - 1)] if kind == "shap" else torch.full_like(self.size, 1.0 / 2 ** (m - 1), dtype=torch.float)
        delta = with_i - without[:, :, None, None]
        return torch.einsum("xi,xbic->bic", w[:, None] * out, delta)


def critic_mode(text: str):
    if text == "exact":
        return 0, 0.0
    if text.startswith("s"):
        return int(text[1:]), 0.0
    if text.startswith("n"):
        return 0, float(text[1:])
    raise SystemExit(f"unknown critic {text}")


def run_seed(args, seed, dev, log):
    game = Game(args.struct, args.m, args.A, seed, dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    g0 = torch.Generator().manual_seed(seed)
    theta = (0.01 * torch.randn(args.m, args.A, args.A, generator=g0)).to(dev).requires_grad_()
    opt = torch.optim.Adam([theta], lr=args.lr, eps=1e-10)
    M, noise = critic_mode(args.critic)
    m, B = args.m, args.batch
    curve, first = [], None
    J0 = float(game.exact_J(theta.detach()))
    for step in range(1, args.updates + 1):
        target = torch.randint(0, args.A, (B, game.G), generator=gen, device=dev)
        lg = game.policy(theta, target)                                           # (B, m, A)
        pi = lg.softmax(-1)
        with torch.no_grad():
            a = torch.multinomial(pi.detach().reshape(B * m, args.A), 1, generator=gen).view(B, m)
        if args.credit == "joint":
            with torch.no_grad():
                R = game.success(a, target).float()
                adv = R - R.mean()
            logp = lg.log_softmax(-1).gather(-1, a[..., None]).squeeze(-1)
            loss = -(adv[:, None] * logp).sum(1).mean()
        else:
            with torch.no_grad():
                if M > 0:
                    with_i, without = game.sampled_table(pi.detach(), a, target, M, gen)
                else:
                    with_i, without = game.exact_table(pi.detach(), a, target)
                if noise > 0:
                    drawn_w = ((m - 1 - game.size).clamp(min=0).float() / m)[:, None, None, None]
                    drawn_o = ((m - game.size).float() / m)[:, None]
                    sw, so = noise * drawn_w, noise * drawn_o
                    with_i = with_i * torch.exp(sw * torch.randn(with_i.shape, generator=gen, device=dev) - sw ** 2 / 2)
                    without = without * torch.exp(so * torch.randn(without.shape, generator=gen, device=dev) - so ** 2 / 2)
                sc = game.scores(args.credit, with_i, without)                       # (B, m, A)
            if args.update == "pg":
                loss = -(sc * pi).sum(-1).sum(-1).mean()
            else:
                spread = sc.max(-1).values - sc.min(-1).values
                keep = spread > 1e-12
                q = ((sc - sc.max(-1, keepdim=True).values) / spread.clamp(min=1e-12)[..., None] / args.tau).softmax(-1)
                ce = -(q * lg.log_softmax(-1)).sum(-1)
                loss = ce[keep].mean() if keep.any() else None
        if loss is not None and torch.isfinite(loss):
            opt.zero_grad()
            loss.backward()
            opt.step()
        if step % args.eval_every == 0 or step == args.updates:
            J = float(game.exact_J(theta.detach()))
            curve.append(round(J, 4))
            if first is None and J >= 0.9:
                first = step
    return {"J_start": round(J0, 6), "J": curve[-1], "first_0.9": first, "curve": curve}


def run(args, log, dev):
    res = {}
    t0 = time.time()
    for seed in range(args.seeds):
        r = run_seed(args, seed, dev, log)
        res[str(seed)] = r
        log(f"seed {seed}: J {r['J_start']:.4g} -> {r['J']:.4f}, first update with J >= 0.9: {r['first_0.9']} "
            f"({time.time() - t0:.0f}s); curve every {args.eval_every}: {r['curve'][:10]} ...")
    Js = [r["J"] for r in res.values()]
    firsts = [r["first_0.9"] for r in res.values()]
    log(f"done: J mean {sum(Js) / len(Js):.4f}, solved {sum(f is not None for f in firsts)}/{len(firsts)}, firsts {firsts}")
    return {"seeds": res}


def summary(folder: Path):
    lines = []
    for p in sorted(folder.glob("pg_*.json")):
        r = json.loads(p.read_text())["result"]["seeds"]
        Js = [x["J"] for x in r.values()]
        fs = [x["first_0.9"] for x in r.values()]
        upd = json.loads(p.read_text())["config"]["updates"]
        mean_first = sum(f if f is not None else 2 * upd for f in fs) / len(fs)
        lines.append(f"{p.stem:36s} J {sum(Js) / len(Js):.3f} solved {sum(f is not None for f in fs)}/{len(fs)} "
                     f"first>=0.9 mean {mean_first:7.0f} (unsolved = 2x updates) {fs}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary_pgame.txt").write_text(text + "\n")


def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    A = 5
    for struct, m in (("g1", 3), ("g2", 4), ("mix", 4), ("gm", 3)):
        game = Game(struct, m, A, 1, dev)
        pi1 = torch.rand(m, A, generator=gen) + 0.1
        pi1 = pi1 / pi1.sum(-1, keepdim=True)
        tgt1 = torch.randint(0, A, (game.G,), generator=gen)
        B = 6
        a = torch.multinomial(pi1, B, replacement=True, generator=gen).T
        pi, target = pi1[None].expand(B, m, A), tgt1[None].expand(B, game.G)
        with_i, without = game.exact_table(pi, a, target)
        # brute force: enumerate all joint values
        allv = torch.tensor(list(itertools.product(range(A), repeat=m)))
        pw = pi1[torch.arange(m)[None], allv].prod(1)
        ok = game.success(allv, tgt1[None].expand(len(allv), -1)).float()
        for b in range(B):
            for M in range(2 ** m):
                keep = game.bits[M]
                match = (allv[:, keep] == a[b, keep]).all(1)
                pk = pw * match / pi1[keep.nonzero().squeeze(1), a[b, keep]].prod() if keep.any() else pw * match
                assert abs(float((pk * ok).sum()) - float(without[M, b])) < 1e-5
                for i in range(m):
                    if keep[i]:
                        continue
                    for c in range(A):
                        k2 = keep.clone()
                        k2[i] = True
                        a2 = a[b].clone()
                        a2[i] = c
                        match2 = (allv[:, k2] == a2[k2]).all(1)
                        pk2 = pw * match2 / pi1[k2.nonzero().squeeze(1), a2[k2]].prod()
                        assert abs(float((pk2 * ok).sum()) - float(with_i[M, b, i, c])) < 1e-5
        # unbiasedness: E over the others of each credit = Q_i(c) - (a constant per part)
        n = len(allv)
        wa, wo = game.exact_table(pi1[None].expand(n, m, A), allv, tgt1[None].expand(n, game.G))
        for kind in ("cf", "marg", "shap", "banz"):
            sc = game.scores(kind, wa, wo)                                            # (n, m, A)
            for i in range(m):
                others = pw / pi1[i, allv[:, i]]
                rows = allv[:, i] == 0                                                # credits of c do not use a_i
                const = None
                for c in range(A):
                    e = float((sc[rows, i, c] * others[rows]).sum())
                    q = float(wa[0, 0, i, c])                                         # Q_i(c)
                    const = q - e if const is None else const
                    assert abs((q - e) - const) < 1e-5, (kind, struct, i, c)
        sm, so = game.sampled_table(pi, a, target, 20000, gen)
        assert (sm - with_i).abs().max() < 0.03 and (so - without).abs().max() < 0.03
        # exact J over uniform targets = brute force over all target tuples (same policy in every context)
        theta = pi1.log()[:, None, :].expand(m, A, A).contiguous()
        tall = torch.tensor(list(itertools.product(range(A), repeat=game.G)))
        Jbf = sum(float((pw * game.success(allv, t[None].expand(n, -1)).float()).sum()) for t in tall) / len(tall)
        assert abs(Jbf - float(game.exact_J(theta))) < 1e-5
    print("check: exact coalition tables = brute force; cf, marg, shap, banz unbiased for Q_i(c) up to a constant; "
          "sampled tables converge to exact; exact J over targets = brute force")
    log = Log(None)
    for credit, critic, update in (("joint", "exact", "pg"), ("cf", "exact", "pg"), ("marg", "s4", "pg"),
                                   ("shap", "n0.5", "pg"), ("banz", "exact", "ce"), ("shap", "s4", "ce")):
        args = parse(["--struct", "mix", "--m", "4", "--credit", credit, "--critic", critic, "--update", update,
                      "--updates", "20", "--batch", "16", "--seeds", "2", "--eval_every", "10"])
        run(args, log, dev)
        print(f"check: {credit} {critic} {update} ran")
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/cells5")
    p.add_argument("--device", default="cpu")
    p.add_argument("--struct", choices=["g1", "g2", "g4", "gm", "mix"], default="g1")
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--A", type=int, default=7)
    p.add_argument("--credit", choices=["joint", "cf", "marg", "shap", "banz"], default="shap")
    p.add_argument("--critic", default="exact", help="exact | sM (M completions) | nX (noise X)")
    p.add_argument("--update", choices=["pg", "ce"], default="pg")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--eval_every", type=int, default=20)
    p.add_argument("--seeds", type=int, default=5)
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
    if not args.name:
        args.name = f"pg_{args.struct}_m{args.m}_{args.credit}_{args.critic}_{args.update}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    res = run(args, log, dev)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": res}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
