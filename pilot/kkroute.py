"""Knights and knaves with ModernBERT (diffusion chat copy, dllm-hub/ModernBERT-large-chat-v0.1), step = block.
The puzzle and an answer window ("Alice is a[MASK]. Bob is a[MASK]. ...") go in; the state between steps is the
hidden state of the whole window. Before every step a gate chooses a move relative to the last block run (MOVES):
next, repeat, skip (one past next), back (one before), rewind (6 before: a loop over the last 7 blocks), STOP; a block
past the last one = STOP; at most --t_max steps. At the end the masks are read out (knight vs knave).
Reward = 1[all right] - lam * blocks. A "pass end" is a step that ran the last block; the answer is trained to be
readable there (and only there). Hypotheses: NOTES_kk.md.
Stages (--stage):
  probe   no training: tokenizer round trip, a masked-word sanity line, accuracy by puzzle size for fixed routes
  sft     the whole model learns the puzzles: cross-entropy on the masks at every pass end of the route; 30 % of
          the batches on the plain route, the others on random walks of MOVES (loops, repeats, skips), so that the
          blocks work as experts in other orders and more passes can help; puzzle size grows (curriculum: the
          largest size goes up by one when the plain route solves --curr_acc of it); saves weights
  gate    the gate learns on the frozen sft model; arms: terminal, critic0, phi (--baseline self | mix | lag), noop;
          --progress adds the share of roles put right at pass ends (potential-based)
  python kkroute.py --check                      CPU, seconds: tiny random model, loader, replays, every arm
  python kkroute.py --summary runs/kk2           tables over finished gate runs
Queue: kk2.sh. Weights: weights.sh (on the server).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import kk
import mbert
from refine import Log, code_version, coalitions, return_to_go, size_table, spearman

ARMS = ["terminal", "critic0", "phi", "noop"]
MOVES = ["next", "repeat", "skip", "back", "rewind", "STOP"]   # relative to the last block run
LETTER = {"next": "N", "repeat": "R", "skip": "K", "back": "B", "rewind": "W", "STOP": "X"}
A = len(MOVES)
REWIND = 6               # rewind runs the block 6 before the last one: with nexts after it, a loop of 7 blocks
WEIGHTS = os.path.expanduser("~/llm_weights/originals/modernbert-large-chat-v0.1")


# ------------------------------------------------------------------------------------------------- batches
class Tasks:
    """Puzzles -> padded token batches with the mask positions and the targets (0 knight, 1 knave)."""

    def __init__(self, tok, n_min, n_max):
        self.tok, self.n_min, self.n_max, self.max_slots = tok, n_min, n_max, n_max
        self.mask = tok.special["[MASK]"]
        self.pad = tok.special.get("[PAD]", 0)
        kn, kv = tok.encode(" knight"), tok.encode(" knave")
        self.role_ids = [kn[-1], kv[-1]]          # ' knight' is one token, ' knave' two: its last piece (probe log)
        self.role_pieces = (kn, kv)
        if self.role_ids[0] == self.role_ids[1]:
            raise SystemExit("knight and knave end in the same token")

    def prompt(self, names, sts):
        window = " ".join(f"{name} is a[MASK]." for name in names)
        return "[CLS][Question]\n" + kk.text(names, sts) + "\n[/Question]\n\n[Answer]\n" + window + "[SEP]"

    def batch(self, rng: random.Random, count: int, device, sizes=None):
        rows, slots, targets, ns = [], [], [], []
        for i in range(count):
            n = sizes[i] if sizes is not None else rng.randint(self.n_min, self.n_max)
            names, sts, sol = kk.make(rng, n)
            ids = self.tok.encode(self.prompt(names, sts))
            pos = [j for j, t in enumerate(ids) if t == self.mask]
            assert len(pos) == n <= self.max_slots, (len(pos), n)
            rows.append(ids)
            slots.append(pos)
            targets.append([0 if r else 1 for r in sol])
            ns.append(n)
        S = max(len(r) for r in rows)
        ids = torch.full((count, S), self.pad, dtype=torch.long)
        keys = torch.zeros(count, S, dtype=torch.bool)
        slot = torch.zeros(count, self.max_slots, dtype=torch.long)
        smask = torch.zeros(count, self.max_slots, dtype=torch.bool)
        tgt = torch.zeros(count, self.max_slots, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            keys[i, :len(r)] = True
            slot[i, :len(slots[i])] = torch.tensor(slots[i])
            smask[i, :len(slots[i])] = True
            tgt[i, :len(slots[i])] = torch.tensor(targets[i])
        to = lambda x: x.to(device)   # noqa: E731
        return {"ids": to(ids), "keys": to(keys), "slot": to(slot), "smask": to(smask), "tgt": to(tgt),
                "n": torch.tensor(ns, device=device)}

    def balanced(self, seed, count, device):
        """A fixed test set with every size n_min..n_max equally often."""
        sizes = [self.n_min + i % (self.n_max - self.n_min + 1) for i in range(count)]
        return self.batch(random.Random(seed), count, device, sizes)


def take(batch, rows):
    return {k: v[rows] for k, v in batch.items()}


def repeat(batch, times):
    return {k: v.repeat_interleave(times, 0) for k, v in batch.items()}


def readout(model, h, batch, role_ids):
    """(B, slots, 2) logits knight / knave at the mask positions."""
    hs = h.gather(1, batch["slot"][..., None].expand(-1, -1, h.shape[-1]))
    return model.logits(hs, role_ids).float()


def right_count(logits, batch):
    return ((logits.argmax(-1) == batch["tgt"]) & batch["smask"]).sum(-1)


def by_n(values, n):
    return {int(k): round(values[n == k].float().mean().item(), 4) for k in n.unique()}


def move_target(pos, move, L):
    """Block a move runs after the block pos (-1: none yet); L = STOP."""
    if move == "STOP":
        return L
    t = {"next": pos + 1, "repeat": max(pos, 0), "skip": pos + 2, "back": max(pos - 1, 0),
         "rewind": max(pos - REWIND, 0)}[move]
    return L if t >= L else t


def walk(rng: random.Random, L, t_max, probs, end_loop=0.0):
    """A random route of MOVES (no STOP inside), ending right after a run of the last block. After the last block
    the walk loops back (rewind) with probability end_loop, else it ends: "think one more loop" gets trained."""
    names, weights = zip(*probs.items())
    route, pos = [], -1
    while len(route) < t_max - 1:
        move = "rewind" if pos == L - 1 and rng.random() < end_loop else rng.choices(names, weights)[0]
        if pos == L - 1 and move != "rewind":
            break
        t = move_target(pos, move, L)
        if t >= L:
            break
        route.append(t)
        pos = t
    if not route or route[-1] != L - 1:
        route.append(L - 1)
    return route


def plans(L):
    """Fixed routes: name -> list of blocks (loopK = the last K blocks once more)."""
    full = list(range(L))
    return {"full": full, "skip_every_4th": [k for k in full if k % 4 != 3],
            "full+loop7": full + full[-7:], "full+loop7x2": full + full[-7:] * 2, "full+loop7x3": full + full[-7:] * 3,
            "full+loop14": full + full[-14:], "full_twice": full + full}


def run_route(model, batch, route, chunk=128):
    outs = []
    for i in range(0, len(batch["ids"]), chunk):
        b = take(batch, slice(i, i + chunk))
        outs.append(model(b["ids"], b["keys"], route))
    return torch.cat(outs)


@torch.no_grad()
def plan_table(model, batch, role_ids, L, lam):
    out = {}
    for name, route in plans(L).items():
        right = right_count(readout(model, run_route(model, batch, route), batch, role_ids), batch) == batch["n"]
        out[name] = {"steps": len(route), "acc": round(right.float().mean().item(), 4),
                     "reward": round((right.float() - lam * len(route)).mean().item(), 4),
                     "acc_by_n": by_n(right, batch["n"]), "_right": right}
    return out


def clean(table):
    return {k: {a: b for a, b in v.items() if a != "_right"} for k, v in table.items()}


# --------------------------------------------------------------------------------------------------- gate
class GateNet(nn.Module):
    """Features of the state -> logits over MOVES (or a value with outputs = 1). The policy adds a fixed prior
    bonus to "next", so it starts near the plain model (next after the last block = STOP); the bonus is part of
    the policy and is learned around, not removed. The hidden state is layer-normalised before use."""

    def __init__(self, d, L, slots, outputs, width=512, prior=0.0):
        super().__init__()
        self.outputs, self.prior = outputs, prior
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, 128)
        self.net = nn.Sequential(nn.Linear(128 + 4 * slots + L + (L + 1) + 2, width), nn.GELU(),
                                 nn.Linear(width, width), nn.GELU(), nn.Linear(width, outputs))

    def forward(self, f):
        out = self.net(torch.cat([self.proj(self.norm(f["pooled"])), f["small"]], -1))
        if self.prior and self.outputs == A:
            out = out + self.prior * F.one_hot(torch.zeros_like(out[:, 0], dtype=torch.long), A).to(out.dtype)
        return out


def features(model, h, batch, role_ids, counts, last, pass_p, t, t_max, L):
    """Gate input: the answer read now and at the last pass end, the slots, block use, the last block, time."""
    lg = readout(model, h, batch, role_ids)
    sm = batch["smask"].float()
    p = lg.softmax(-1)[..., 0] * sm
    conf = (lg.softmax(-1).max(-1).values - 0.5) * 2 * sm
    hs = h.gather(1, batch["slot"][..., None].expand(-1, -1, h.shape[-1])).float()
    pooled = (hs * sm[..., None]).sum(1) / sm.sum(1, keepdim=True).clamp(min=1)
    passes = counts[:, L - 1:L] / 4.0
    small = torch.cat([p, conf, pass_p * sm, sm, counts / 10.0, F.one_hot(last, L + 1).float(), passes,
                       torch.full_like(p[:, :1], t / t_max)], -1)
    return {"pooled": pooled, "small": small}, lg


@torch.no_grad()
def play(model, gate, batch, role_ids, u_act, lam, t_max, L, greedy=False, record=False,
         base_mask=None, base="self", lag=None, lag_temp=2.0):
    """One episode per row; u_act (B, T): the gate's randomness (inverse CDF), as in refine.play. Records the
    gate inputs, moves, blocks and the right count of the answer at the last pass end before / after each step."""
    B = len(batch["ids"])
    dev = batch["ids"].device
    h = model.embed(batch["ids"])
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    steps = torch.zeros(B, device=dev)
    counts = torch.zeros(B, L, device=dev)
    last = torch.full((B,), L, dtype=torch.long, device=dev)     # one-hot index L = no block yet
    pos = torch.full((B,), -1, dtype=torch.long, device=dev)
    pass_right = torch.zeros(B, dtype=torch.long, device=dev)
    pass_p = torch.full((B, batch["smask"].shape[1]), 0.5, device=dev)
    calls = 0
    rec = {k: [] for k in ("pooled", "small", "act", "block", "valid", "right_before", "right_after")}
    for t in range(t_max):
        f, lg = features(model, h, batch, role_ids, counts, last, pass_p, t, t_max, L)
        logits = gate(f).float()
        if greedy:
            act = logits.argmax(-1)
        else:
            prob = logits.softmax(-1)
            if base_mask is not None and base != "self":
                uni = torch.full_like(prob, 1.0 / A)
                other = (lag(f).float() / lag_temp).softmax(-1) if base == "lag" else 0.5 * prob + 0.5 * uni
                prob = torch.where(base_mask[:, t:t + 1], other, prob)
            act = torch.searchsorted(prob.cumsum(-1), u_act[:, t:t + 1].contiguous()).squeeze(1).clamp(max=A - 1)
        act = torch.where(done, torch.full_like(act, A - 1), act)
        target = torch.stack([pos + 1, pos.clamp(min=0), pos + 2, (pos - 1).clamp(min=0),
                              (pos - REWIND).clamp(min=0), torch.full_like(pos, L)], 1).gather(1, act[:, None]).squeeze(1)
        block = torch.where(target >= L, torch.full_like(target, L), target)
        go = ~done & (block < L)
        for k in block[go].unique().tolist():
            rows = (go & (block == k)).nonzero().flatten()
            h[rows] = model.blocks[k](h[rows], batch["keys"][rows])
            calls += len(rows)
        before = pass_right.clone()
        ends = go & (block == L - 1)
        if bool(ends.any()):
            lg_after = readout(model, h, batch, role_ids)
            pass_right = torch.where(ends, right_count(lg_after, batch), pass_right)
            pass_p = torch.where(ends[:, None], lg_after.softmax(-1)[..., 0], pass_p)
        if record:
            for key, v in (("pooled", f["pooled"]), ("small", f["small"]), ("act", act), ("block", block),
                           ("valid", ~done), ("right_before", before), ("right_after", pass_right.clone())):
                rec[key].append(v)
        steps += go.float()
        counts[go, block[go]] += 1
        last = torch.where(go, block, last)
        pos = torch.where(go, block, pos)
        done = done | (block == L)
        if bool(done.all()):
            break
    correct = right_count(readout(model, h, batch, role_ids), batch) == batch["n"]
    out = {"reward": correct.float() - lam * steps, "correct": correct, "steps": steps, "calls": calls}
    if record:
        T = len(rec["act"])
        for key, v in rec.items():
            out[key] = torch.stack(v, 1)
        if T < t_max:                                   # pad to t_max so coalition masks line up
            pad = t_max - T
            fill = {"valid": torch.zeros(B, pad, dtype=torch.bool, device=dev),
                    "act": torch.full((B, pad), A - 1, dtype=torch.long, device=dev),
                    "block": torch.full((B, pad), L, dtype=torch.long, device=dev)}
            for key in out:
                if key in fill:
                    out[key] = torch.cat([out[key], fill[key]], 1)
                elif key in ("pooled", "small", "right_before", "right_after"):
                    z = out[key]
                    out[key] = torch.cat([z, z[:, -1:].expand(*([-1, pad] + [-1] * (z.dim() - 2)))], 1)
    return out


def play_chunks(model, gate, batch, role_ids, u_act, lam, t_max, L, chunk, base_mask=None, **kw):
    rewards, calls = [], 0
    for i in range(0, len(batch["ids"]), chunk):
        sl = slice(i, i + chunk)
        o = play(model, gate, take(batch, sl), role_ids, u_act[sl], lam, t_max, L,
                 base_mask=None if base_mask is None else base_mask[sl], **kw)
        rewards.append(o["reward"])
        calls += o["calls"]
    return torch.cat(rewards), calls


@torch.no_grad()
def play_fixed(model, batch, role_ids, blocks, keep, lam, L, chunk):
    """The older game: observed blocks in order, those with keep False skipped."""
    rewards, calls = [], 0
    for i in range(0, len(batch["ids"]), chunk):
        sl = slice(i, i + chunk)
        b, a, kp = take(batch, sl), blocks[sl], keep[sl]
        h = model.embed(b["ids"])
        steps = torch.zeros(len(a), device=a.device)
        for t in range(a.shape[1]):
            go = (a[:, t] < L) & kp[:, t]
            for k in a[go, t].unique().tolist():
                rows = (go & (a[:, t] == k)).nonzero().flatten()
                h[rows] = model.blocks[k](h[rows], b["keys"][rows])
                calls += len(rows)
            steps += go.float()
        correct = right_count(readout(model, h, b, role_ids), b) == b["n"]
        rewards.append(correct.float() - lam * steps)
    return torch.cat(rewards), calls


# ------------------------------------------------------------------------------------------------- stages
def load_model(args, dev, dtype, weights=None):
    if args.check:
        return args._tiny_model.to(dev, dtype), args._tiny_tok
    model, tok, _ = mbert.load(args.weights_dir, dev, dtype, weights)
    return model, tok


def stage_probe(args, log):
    dev = torch.device(args.device)
    model, tok = load_model(args, dev, torch.bfloat16 if dev.type == "cuda" else torch.float32, args.init or None)
    model.eval()
    tasks = Tasks(tok, args.n_min, args.n_max)
    log(f"roles: ' knight' -> {tasks.role_pieces[0]}, ' knave' -> {tasks.role_pieces[1]}")
    names, sts, _ = kk.make(random.Random(7), 3)
    p = tasks.prompt(names, sts)
    ids = tok.encode(p)
    log(f"example prompt ({len(ids)} tokens), round trip equal: {tok.decode(ids) == p}")
    test = tasks.balanced(12345, args.test, dev)
    log(f"test set: {args.test} puzzles, sizes {args.n_min}..{args.n_max}, tokens up to {test['ids'].shape[1]}")
    table = plan_table(model, test, tasks.role_ids, len(model.blocks), args.lam)
    for name, row in table.items():
        log(f"route {name} ({row['steps']} blocks): acc {row['acc']} by size {row['acc_by_n']}")
    return {"routes": clean(table)}


def stage_sft(args, log):
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    model, tok = load_model(args, dev, torch.float32, args.init or None)
    tasks = Tasks(tok, args.n_min, args.n_max)
    L = len(model.blocks)
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    test = tasks.balanced(12345, args.test, dev)
    use_amp = dev.type == "cuda"
    level = args.curr_start
    probs = {"next": args.walk_next, "repeat": 0.04, "skip": 0.03, "back": 0.02, "rewind": 0.03}
    curve, levels = [], [(0, level)]
    t0 = time.time()
    log(f"curriculum: largest size {level} at start, up by one when the plain route solves >= {args.curr_acc} of it")
    for step in range(1, args.sft_steps + 1):
        model.train()
        sizes = [level if rng.random() < 0.5 else rng.randint(args.n_min, level) for _ in range(args.sft_batch)]
        b = tasks.batch(rng, args.sft_batch, dev, sizes)
        route = list(range(L)) if rng.random() < args.plain_share else walk(rng, L, args.t_max, probs, args.end_loop)
        for g in opt.param_groups:
            g["lr"] = args.sft_lr * min(1.0, step / 100)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h = model.embed(b["ids"])
            outs = []
            for k in route:
                h = checkpoint(model.blocks[k], h, b["keys"], use_reentrant=False) if use_amp else model.blocks[k](h, b["keys"])
                if k == L - 1:
                    outs.append(readout(model, h, b, tasks.role_ids))
        losses = [F.cross_entropy(lg[b["smask"]], b["tgt"][b["smask"]]) for lg in outs]
        loss = sum(losses) / len(losses)
        if not torch.isfinite(loss):
            log(f"sft step {step}: non-finite loss, step skipped")
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.sft_steps:
            sec = (time.time() - t0) / step
            mem = int(torch.cuda.max_memory_allocated(dev) / 2 ** 20) if use_amp else 0
            log(f"sft step {step}/{args.sft_steps}: loss {loss.item():.4f} (route of {len(route)} blocks, "
                f"{len(outs)} pass ends, losses at them {[round(x.item(), 3) for x in losses]}), sizes up to {level}, "
                f"{sec:.2f}s/step, ~{sec * (args.sft_steps - step) / 60:.0f} min left, GPU peak {mem} MiB")
        if level < args.n_max and step % args.curr_every == 0:
            model.eval()
            chk = tasks.batch(random.Random(step), 128, dev, [level] * 128)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                right = right_count(readout(model, run_route(model, chk, list(range(L))), chk, tasks.role_ids), chk)
            acc = (right == chk["n"]).float().mean().item()
            if acc >= args.curr_acc:
                level += 1
                levels.append((step, level))
                log(f"curriculum: size {level - 1} solved {acc:.3f} >= {args.curr_acc}: largest size now {level}")
        if step % args.sft_eval_every == 0 or step == args.sft_steps:
            model.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                table = plan_table(model, test, tasks.role_ids, L, args.lam)
            curve.append({"step": step, "loss": round(loss.item(), 4), "level": level, "routes": clean(table)})
            log(f"sft step {step} TEST (sizes {args.n_min}..{args.n_max}): " + "; ".join(
                f"{k} ({v['steps']}) acc {v['acc']} {v['acc_by_n']}" for k, v in table.items()))
    out = Path(args.out) / "weights"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"sft_s{args.seed}.safetensors"
    mbert.write_safetensors(str(path), {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})
    log(f"saved {path}")
    return {"curve": curve, "levels": levels, "final": curve[-1] if curve else None}


def credit_by_kind(out, adv, L, n):
    """Mean credit by kind of decision. Right counts are those of the answer at the last pass end."""
    valid = out["valid"]
    blk = valid & (out["block"] < L)
    stop = valid & (out["block"] == L)
    rb, ra = out["right_before"], out["right_after"]
    done_before = rb == n[:, None]
    end = blk & (out["block"] == L - 1)
    kinds = {"stop_when_right": stop & done_before, "stop_when_wrong": stop & ~done_before,
             "pass_end_fixes": end & (ra > rb), "pass_end_breaks": end & (ra < rb), "pass_end_same": end & (ra == rb),
             "block_mid_pass": blk & ~end, "block_after_right": blk & done_before}
    return {k: (round(adv[m].mean().item(), 4) if m.any() else None, int(m.sum())) for k, m in kinds.items()}


def stage_gate(args, log):
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    weights = None if args.check else (args.sft or str(Path(args.out) / "weights" / f"sft_s{args.seed}.safetensors"))
    model, tok = load_model(args, dev, torch.bfloat16 if dev.type == "cuda" else torch.float32, weights)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tasks = Tasks(tok, args.n_min, args.n_max)
    L = len(model.blocks)
    d = model.cfg["hidden_size"]
    rng = random.Random(1000 + args.seed)
    gen = torch.Generator(device=dev).manual_seed(1000 + args.seed)
    test = tasks.balanced(12345, args.test, dev)
    ptab = plan_table(model, test, tasks.role_ids, L, args.lam)
    stacked = torch.stack([v["_right"].float() - args.lam * v["steps"] for v in ptab.values()], 1)
    oracle = torch.maximum(stacked.max(1).values, torch.zeros(len(stacked), device=dev))
    heur = clean(ptab)
    heur["oracle"] = {"reward": round(oracle.mean().item(), 4), "reward_by_n": by_n(oracle, test["n"])}
    log(f"fixed routes (lam {args.lam}, sizes {args.n_min}..{args.n_max}): "
        + "; ".join(f"{k} ({v['steps']}) reward {v['reward']} acc {v['acc']} {v['acc_by_n']}" for k, v in heur.items()
                    if k != "oracle") + f"; oracle (best fixed route per task) {heur['oracle']['reward']}")
    slots = tasks.max_slots
    gate = GateNet(d, L, slots, A, prior=args.prior).to(dev)
    opt = torch.optim.Adam(gate.parameters(), lr=args.lr)
    value = vopt = lag = None
    if args.arm == "critic0":
        value = GateNet(d, L, slots, 1).to(dev)
        vopt = torch.optim.Adam(value.parameters(), lr=args.value_lr)
    if args.baseline == "lag":
        lag = GateNet(d, L, slots, A, prior=args.prior).to(dev)
        lag.load_state_dict(gate.state_dict())
        for p in lag.parameters():
            p.requires_grad_(False)
    table = size_table(args.t_max, dev)
    G, T = args.group, args.t_max
    curve, stats = [], {}
    episodes = calls_real = skipped = 0
    t0 = time.time()

    def note(k, v):
        if v is not None and math.isfinite(v):
            stats.setdefault(k, []).append(float(v))

    def evaluate():
        gate.eval()
        parts = [play(model, gate, take(test, slice(i, i + args.chunk)), tasks.role_ids, None, args.lam, T, L,
                      greedy=True) for i in range(0, len(test["ids"]), args.chunk)]
        o = {k: torch.cat([x[k] for x in parts]) for k in ("reward", "correct", "steps")}
        return {"reward": round(o["reward"].mean().item(), 4), "acc": round(o["correct"].float().mean().item(), 4),
                "steps": round(o["steps"].mean().item(), 2), "acc_by_n": by_n(o["correct"], test["n"]),
                "reward_by_n": by_n(o["reward"], test["n"]), "steps_by_n": by_n(o["steps"], test["n"]),
                "spearman_steps_n": spearman(o["steps"], test["n"].float())}

    e = evaluate()
    curve.append({"update": 0, "test": e})
    log(f"update 0 TEST {e}")
    last_out = None
    for update in range(1, args.updates + 1):
        b = repeat(tasks.batch(rng, args.tasks, dev), G)
        B = len(b["ids"])
        u_act = torch.rand(B, T, generator=gen, device=dev)
        gate.eval()
        out = play(model, gate, b, tasks.role_ids, u_act, args.lam, T, L, record=True)
        episodes += B
        calls_real += out["calls"]
        valid, R = out["valid"], out["reward"]
        if args.arm == "terminal":
            base = R.view(-1, G).mean(1).repeat_interleave(G)
            credit = (R - base)[:, None] * valid.float()
        elif args.arm == "critic0":
            feats = {"pooled": out["pooled"][valid], "small": out["small"][valid]}
            with torch.no_grad():
                v = torch.zeros(valid.shape, device=dev)
                v[valid] = value(feats).squeeze(-1)
            nxt = torch.cat([v[:, 1:], torch.zeros(B, 1, device=dev)], 1)
            lastd = valid & ~torch.cat([valid[:, 1:], torch.zeros(B, 1, dtype=torch.bool, device=dev)], 1)
            nxt = torch.where(lastd, R[:, None].expand_as(v), nxt)
            credit = (nxt - v) * valid.float()
            vloss = F.mse_loss(value(feats).squeeze(-1), R[:, None].expand_as(v)[valid])
            if torch.isfinite(vloss):
                vopt.zero_grad()
                vloss.backward()
                torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0)
                vopt.step()
            note("value_loss", vloss.item())
        elif args.arm == "phi":
            z, coef = coalitions(valid, args.M, gen, table)
            Mt = z.shape[1]
            fresh = torch.rand(B, Mt, T, generator=gen, device=dev)
            u2 = torch.where(z, fresh, u_act[:, None].expand(B, Mt, T)).reshape(B * Mt, T)
            rz, c = play_chunks(model, gate, repeat(b, Mt), tasks.role_ids, u2, args.lam, T, L, args.chunk,
                                base_mask=z.reshape(B * Mt, T), base=args.baseline, lag=lag, lag_temp=args.lag_temp)
            calls_real += c
            phi = (coef * (R[:, None] - rz.view(B, Mt))[..., None]).sum(1)
            credit = return_to_go(phi) * valid.float()
            note("phi_abs", phi[valid].abs().mean().item())
        elif args.arm == "noop":
            blocks = valid & (out["block"] < L)
            z, coef = coalitions(blocks, args.M, gen, table)
            Mt = z.shape[1]
            rz, c = play_fixed(model, repeat(b, Mt), tasks.role_ids, out["block"].repeat_interleave(Mt, 0),
                               ~z.reshape(B * Mt, T), args.lam, L, args.chunk)
            calls_real += c
            phi = (coef * (R[:, None] - rz.view(B, Mt))[..., None]).sum(1)
            credit = return_to_go(phi) * valid.float()
            note("phi_abs", phi[blocks].abs().mean().item() if blocks.any() else 0.0)
        else:
            raise ValueError(args.arm)
        if args.progress:   # potential-based (Ng 1999): roles right at the last pass end, at the end minus now
            lastd = valid & ~torch.cat([valid[:, 1:], torch.zeros(B, 1, dtype=torch.bool, device=dev)], 1)
            phi_end = (out["right_after"].float() * lastd).sum(1) / b["n"]
            credit = credit + (phi_end[:, None] - out["right_before"].float() / b["n"][:, None]) * valid.float()
        scale = R.std().clamp(min=0.01)       # one scale for every arm: a tiny credit stays tiny
        adv = (credit / scale).clamp(-args.adv_clip, args.adv_clip)
        if not torch.isfinite(adv).all():
            skipped += 1
            log(f"update {update}: non-finite credit, update skipped ({skipped} so far)")
            continue
        for kind, (m, cnt) in credit_by_kind(out, adv, L, b["n"]).items():
            note("credit_" + kind, m)
            note("share_" + kind, cnt / max(1, int(valid.sum())))
        gate.train()
        logits = gate({"pooled": out["pooled"][valid], "small": out["small"][valid]}).float()
        logp = logits.log_softmax(-1)
        chosen = logp.gather(1, out["act"][valid][:, None]).squeeze(1)
        ent = -(logp.exp() * logp).sum(-1)
        loss = -(adv[valid].detach() * chosen).mean() - args.entropy * ent.mean()
        if not torch.isfinite(loss):
            skipped += 1
            log(f"update {update}: non-finite loss, update skipped ({skipped} so far)")
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        if lag is not None:
            with torch.no_grad():
                for pl, p in zip(lag.parameters(), gate.parameters()):
                    pl.mul_(1 - args.lag_tau).add_(p, alpha=args.lag_tau)
        acts = out["act"][valid]
        note("train_reward", R.mean().item())
        note("train_acc", out["correct"].float().mean().item())
        note("train_steps", out["steps"].mean().item())
        note("entropy", ent.mean().item())
        for m, name in enumerate(MOVES):
            note("share_" + name, (acts == m).float().mean().item())
        last_out = (b, out, adv)
        if update % args.log_every == 0 or update == args.updates:
            mean = {k: round(sum(v) / len(v), 4) for k, v in stats.items()}
            stats = {}
            sec = (time.time() - t0) / update
            mem = int(torch.cuda.max_memory_allocated(dev) / 2 ** 20) if dev.type == "cuda" else 0
            log(f"update {update}/{args.updates} ({sec:.2f}s/update, ~{sec * (args.updates - update) / 60:.0f} min "
                f"left, GPU peak {mem} MiB): episodes {episodes}, block calls {calls_real}, "
                + ", ".join(f"{k} {v}" for k, v in mean.items()))
            row = {"update": update, "episodes": episodes, "calls": calls_real, "train": mean}
            if update % args.eval_every == 0 or update == args.updates:
                row["test"] = evaluate()
                log(f"update {update} TEST {row['test']}")
            curve.append(row)
    examples = []
    if last_out is not None:
        b, out, adv = last_out
        for i in range(min(12, len(b["ids"]))):
            steps = [f"{LETTER[MOVES[int(out['act'][i, t])]]}{int(out['block'][i, t]) if int(out['block'][i, t]) < L else ''}"
                     f"({float(adv[i, t]):+.2f}|{int(out['right_after'][i, t])}/{int(b['n'][i])})"
                     for t in range(T) if bool(out["valid"][i, t])]
            examples.append({"n": int(b["n"][i]), "reward": round(float(out["reward"][i]), 4),
                             "correct": bool(out["correct"][i]), "route": steps})
        log("examples, last training update: move (N next, R repeat, K skip, B back, W rewind, X STOP) + block "
            "(credit | roles right at the last pass end / size):")
        for ex in examples:
            log(f"  size {ex['n']} reward {ex['reward']} {'right' if ex['correct'] else 'wrong'}: " + " ".join(ex["route"]))
    final = evaluate()
    log(f"FINAL TEST {final}")
    tests = [r["test"]["reward"] for r in curve if "test" in r]
    return {"fixed_routes": heur, "curve": curve, "final": final, "mean_test_reward_over_curve": sum(tests) / len(tests),
            "examples": examples, "calls": calls_real, "episodes": episodes, "skipped_updates": skipped}


# -------------------------------------------------------------------------------------------------- summary
def summary(folder: Path):
    rows = []
    for p in sorted(folder.glob("*.json")):
        r = json.loads(p.read_text())
        c = r["config"]
        if c.get("stage") != "gate":
            continue
        name = c["arm"] + ("_" + c["baseline"] if c["arm"] == "phi" else "") + ("_prog" if c.get("progress") else "")
        rows.append((c["seed"], name, r["result"]))
    lines = []
    for seed in sorted({s for s, _, _ in rows}):
        res = [x for x in rows if x[0] == seed]
        fixed = res[0][2]["fixed_routes"]
        lines.append(f"seed {seed}: fixed routes " + "; ".join(
            f"{k} {v['reward']}" for k, v in fixed.items()))
        lines.append(f"  {'arm':18s} reward  acc    blocks  reward by size / blocks by size")
        for _, name, r in sorted(res, key=lambda x: -x[2]["final"]["reward"]):
            f = r["final"]
            lines.append(f"  {name:18s} {f['reward']:.4f} {f['acc']:.4f} {f['steps']:6.1f}  {f['reward_by_n']} / "
                         f"{f['steps_by_n']}")
    text = "\n".join(lines)
    print(text)
    (folder / "summary.txt").write_text(text + "\n")


# ---------------------------------------------------------------------------------------------------- check
def tiny(args):
    """A tiny random ModernBERT and a byte-level tokenizer with ' knight' / ' knave' as tokens, written in the
    original layout (HF names) and loaded back through mbert.load."""
    enc = mbert.bytes_to_unicode()
    vocab = {c: i for i, c in enumerate(enc.values())}
    merges = []
    for w in (" knight", " knave"):
        s = "".join(enc[x] for x in w.encode())
        cur = s[0]
        for ch in s[1:]:
            merges.append(f"{cur} {ch}")
            cur += ch
            vocab.setdefault(cur, len(vocab))
    specials = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
    added = [{"id": len(vocab) + i, "content": s, "special": True, "lstrip": s == "[MASK]"} for i, s in enumerate(specials)]
    tj = {"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "added_tokens": added,
          "pre_tokenizer": {"type": "ByteLevel", "use_regex": True}, "normalizer": None}
    cfg = {"hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 9, "intermediate_size": 48,
           "global_attn_every_n_layers": 3, "local_attention": 16, "global_rope_theta": 160000.0,
           "local_rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": len(vocab) + len(specials) + 3}
    model = mbert.ModernBert(cfg)
    folder = tempfile.mkdtemp()
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(cfg, f)
    with open(os.path.join(folder, "tokenizer.json"), "w") as f:
        json.dump(tj, f)
    sub = {"attn_norm": "attn_norm", "Wqkv": "attn.Wqkv", "Wo": "attn.Wo", "mlp_norm": "mlp_norm", "Wi": "mlp.Wi",
           "Wo_mlp": "mlp.Wo"}
    top = {"tok.weight": "model.embeddings.tok_embeddings.weight", "emb_norm.weight": "model.embeddings.norm.weight",
           "final_norm.weight": "model.final_norm.weight", "head_dense.weight": "head.dense.weight",
           "head_norm.weight": "head.norm.weight", "decoder_bias": "decoder.bias"}
    hf = {}
    for name, t in model.state_dict().items():
        parts = name.split(".")
        hf[f"model.layers.{parts[1]}.{sub[parts[2]]}.weight" if parts[0] == "blocks" else top[name]] = t
    hf["decoder.weight"] = model.tok.weight
    mbert.write_safetensors(os.path.join(folder, "model.safetensors"), hf)
    loaded, tok, _ = mbert.load(folder, "cpu", torch.float32)
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2), k1
    return loaded, tok


def check():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    args = parse([])
    args.check = True
    args._tiny_model, args._tiny_tok = tiny(args)
    print("check: loader reads the original layout back exactly")
    tok = args._tiny_tok
    s = "[CLS]Alice is a[MASK]. Bob says: \"x\"[SEP]"
    assert tok.decode(tok.encode(s)) == s, tok.decode(tok.encode(s))
    rng = random.Random(0)
    for n in range(2, 9):
        for _ in range(30):
            names, sts, sol = kk.make(rng, n)
            assert len(kk.solutions(sts, n)) == 1 and len(sts) <= 2 * n
    print("check: puzzles of 2..8 have one solution; tokenizer round trip ok")
    L = 9
    for _ in range(200):
        r = walk(rng, L, 30, {"next": 0.8, "repeat": 0.05, "skip": 0.05, "back": 0.05, "rewind": 0.05}, 0.5)
        assert r[-1] == L - 1 and len(r) <= 30 and all(0 <= k < L for k in r)
    lens = [len(walk(random.Random(i), 28, 100, {"next": 0.88, "repeat": 0.04, "skip": 0.03, "back": 0.02,
                                                  "rewind": 0.03}, 0.4)) for i in range(2000)]
    ends = [sum(1 for k in walk(random.Random(i), 28, 100, {"next": 0.88, "repeat": 0.04, "skip": 0.03, "back": 0.02,
                                                             "rewind": 0.03}, 0.4) if k == 27) for i in range(2000)]
    print(f"check: sft walks on 28 blocks: mean length {sum(lens) / len(lens):.1f}, max {max(lens)}, "
          f"pass ends per walk {sum(ends) / len(ends):.2f}")
    assert move_target(L - 1, "next", L) == L and move_target(-1, "next", L) == 0 and move_target(2, "rewind", L) == 0
    print("check: random walks end with the last block")
    args.n_min, args.n_max, args.test, args.t_max = 2, 4, 21, 24
    args.out = tempfile.mkdtemp()
    log = Log(None)
    stage_probe(args, log)
    args.sft_steps, args.sft_batch, args.sft_eval_every, args.log_every, args.curr_every = 6, 4, 6, 3, 2
    args.curr_start, args.curr_acc = 2, 0.0          # the level must go up in the check
    r = stage_sft(args, log)
    assert r["levels"][-1][1] > 2, r["levels"]
    print(f"check: sft ran, curriculum levels {r['levels']}")
    model, tok = args._tiny_model, args._tiny_tok
    tasks = Tasks(tok, 2, 4)
    b = tasks.batch(random.Random(1), 6, "cpu")
    gate = GateNet(32, L, tasks.max_slots, A, prior=2.0).eval()
    u = torch.rand(6, 24)
    o1 = play(model, gate, b, tasks.role_ids, u, 0.003, 24, L, record=True)
    o2 = play(model, gate, b, tasks.role_ids, u, 0.003, 24, L)
    assert torch.equal(o1["reward"], o2["reward"]), "same numbers must repeat the episode"
    r3, _ = play_fixed(model, b, tasks.role_ids, o1["block"], torch.ones(6, 24, dtype=torch.bool), 0.003, L, 4)
    assert torch.allclose(r3, o1["reward"]), "noop with all kept must repeat the episode"
    g10 = GateNet(32, L, tasks.max_slots, A, prior=10.0).eval()
    og = play(model, g10, b, tasks.role_ids, None, 0.003, 24, L, greedy=True, record=True)
    assert torch.all(og["steps"] == L), og["steps"]
    assert og["block"][0, :L].tolist() == list(range(L)) and int(og["right_after"][0, L - 1]) == int(
        right_count(readout(model, run_route(model, take(b, slice(0, 1)), list(range(L))), take(b, slice(0, 1)),
                            tasks.role_ids), take(b, slice(0, 1)))[0])
    print("check: replays repeat the episode; a strong prior plays the plain route and reads the answer at its end")
    args.updates, args.tasks, args.group, args.M, args.chunk, args.eval_every = 3, 2, 2, 2, 4, 3
    for arm, base, prog in [("terminal", "self", False), ("critic0", "self", False), ("phi", "self", False),
                            ("phi", "mix", False), ("phi", "lag", False), ("noop", "self", False),
                            ("terminal", "self", True), ("phi", "mix", True)]:
        args.arm, args.baseline, args.progress = arm, base, prog
        res = stage_gate(args, log)
        assert res["skipped_updates"] == 0
        print(f"check: gate arm {arm} baseline {base} progress {prog} ran, final {res['final']['reward']}")
    print("check: all passed")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["probe", "sft", "gate"], default="probe")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", default="")
    p.add_argument("--name", default="")
    p.add_argument("--out", default="runs/kk2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights_dir", default=WEIGHTS)
    p.add_argument("--init", default="", help="sft / probe: start from these weights (our names) instead of the originals")
    p.add_argument("--sft", default="", help="gate: fine-tuned weights (default OUT/weights/sft_sSEED.safetensors)")
    p.add_argument("--n_min", type=int, default=2)
    p.add_argument("--n_max", type=int, default=8)
    p.add_argument("--t_max", type=int, default=100, help="most decisions per episode (and blocks per sft route)")
    p.add_argument("--lam", type=float, default=0.003, help="reward = correct - lam * blocks run")
    p.add_argument("--test", type=int, default=1022, help="fixed test puzzles, sizes n_min..n_max equally often")
    p.add_argument("--sft_steps", type=int, default=2500)
    p.add_argument("--sft_batch", type=int, default=32)
    p.add_argument("--sft_lr", type=float, default=2e-5)
    p.add_argument("--sft_eval_every", type=int, default=500)
    p.add_argument("--plain_share", type=float, default=0.3, help="sft: share of batches on the plain route")
    p.add_argument("--walk_next", type=float, default=0.88, help="sft random walks: weight of 'next' (others fixed)")
    p.add_argument("--end_loop", type=float, default=0.4, help="sft random walks: chance to loop again after the last block")
    p.add_argument("--curr_start", type=int, default=5, help="sft: largest puzzle size at the start")
    p.add_argument("--curr_acc", type=float, default=0.85)
    p.add_argument("--curr_every", type=int, default=100)
    p.add_argument("--arm", choices=ARMS, default="terminal")
    p.add_argument("--baseline", choices=["self", "mix", "lag"], default="self")
    p.add_argument("--progress", action="store_true", help="gate: add the potential-based progress credit")
    p.add_argument("--lag_tau", type=float, default=0.01)
    p.add_argument("--lag_temp", type=float, default=2.0)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--tasks", type=int, default=32)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--prior", type=float, default=4.0, help="gate bonus for 'next' (4: P(next) ~0.92 per step)")
    p.add_argument("--chunk", type=int, default=256, help="rows per replay / test chunk (memory)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--value_lr", type=float, default=3e-5)
    p.add_argument("--adv_clip", type=float, default=5.0)
    p.add_argument("--entropy", type=float, default=0.001)
    p.add_argument("--eval_every", type=int, default=50)
    p.add_argument("--log_every", type=int, default=10)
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
    if not args.name:
        args.name = f"{args.stage}_s{args.seed}"
    out = Path(args.out)
    log = Log(out / f"{args.name}.log")
    log(f"start {args.name}: code {code_version()}, config {json.dumps(vars(args))}")
    t0 = time.time()
    result = {"probe": stage_probe, "sft": stage_sft, "gate": stage_gate}[args.stage](args, log)
    rec = {"config": vars(args), "code": code_version(), "seconds": round(time.time() - t0, 1), "result": result}
    tmp = out / f"{args.name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / f"{args.name}.json")
    log(f"done {args.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
