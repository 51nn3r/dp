"""BERT-style arithmetic modulo 10, with a diagnostic training protocol.

Python 3.9+, PyTorch >= 2.3. Configure Config below; no CLI required.
No auxiliary arithmetic labels or handcrafted evaluation in the model:
the network still predicts only the final residue.

Modes:
    sanity     -- fit the same complete 300 one-operation examples.
    curriculum -- advance through lengths only when the current task
                  is mastered; retain previously learned lengths.
    mixed      -- train on all configured lengths from the start.

Run locally. Saved outputs are separated by mode.
"""
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    # Training protocol
    mode: str = "curriculum"  # "sanity", "curriculum", "mixed"
    ops_min: int = 1
    ops_max: int = 6
    test_ops: Tuple[int, ...] = tuple(range(1, 11))
    updates: int = 50_000
    sanity_updates: int = 3_000
    batch: int = 128
    eval_batch: int = 128
    every: int = 250
    n_test: int = 500
    seed: int = 0
    # Curriculum: do not skip an unmastered level.
    promotion_acc: float = 0.99
    promotion_patience: int = 2
    require_exact_one_op: bool = True
    stop_when_mastered: bool = False

    # Same bidirectional independent-layer encoder family.
    d: int = 128
    heads: int = 4
    layers: int = 6
    dropout: float = 0.1
    position: str = "sinusoidal"  # "sinusoidal" / "learned"
    norm_first: bool = True  # True: pre-LN, False: original post-LN
    layer_norm_eps: float = 1e-5
    init: str = "torch"  # "torch" / original "bert" (std=.02)

    # Optimizer
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 500
    schedule: str = "constant"  # "constant" / "cosine"
    clip: float = 1.0
    device: str = "auto"
    amp: bool = True
    out: str = "runs/bert_arith_v2"


# For a comparison that changes only the positional encoding:
# CONFIG = Config(mode="mixed", position="sinusoidal", norm_first=False,
#                 init="bert", layer_norm_eps=1e-12, every=500)
# To reproduce the original architecture, set position="learned" as well.
CONFIG = Config()
PLUS, LP, RP, CLS, VOCAB = 11, 14, 15, 16, 32
OP_NAMES = ("+", "-", "*")


def operation(op, a, b):
    if op == 0:
        return (a + b) % 10
    if op == 1:
        return (a - b) % 10
    return (a * b) % 10


def gen_expr(n_ops, rng):
    # Original fully parenthesized generator.
    if n_ops == 0:
        d = rng.randrange(10)
        return [d + 1], d
    k = rng.randrange(n_ops)
    lt, lv = gen_expr(k, rng)
    rt, rv = gen_expr(n_ops - 1 - k, rng)
    op = rng.randrange(3)
    return [LP] + lt + [PLUS + op] + rt + [RP], operation(op, lv, rv)


def tasks(batch, n_ops, rng, device="cpu"):
    xs, ys = zip(*(gen_expr(n_ops, rng) for _ in range(batch)))
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def one_op_table(device="cpu"):
    # All 3 * 10 * 10 distinct one-operation inputs.
    # This is deliberately a competency / memorization test, not a
    # holdout of unseen expressions.
    xs, ys = [], []
    for op in range(3):
        for a in range(10):
            for b in range(10):
                xs.append([LP, a + 1, PLUS + op, b + 1, RP])
                ys.append(operation(op, a, b))
    if len(set(map(tuple, xs))) != 300:
        raise RuntimeError("One-operation encoding is not injective")
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def sinusoidal_positions(max_len, d):
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    inv = torch.exp(
        torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10_000.0) / d)
    )
    phase = pos * inv
    pe = torch.zeros(max_len, d, dtype=torch.float32)
    pe[:, 0::2] = phase.sin()
    pe[:, 1::2] = phase[:, : d // 2].cos()
    return pe


class BertArith(nn.Module):
    def __init__(self, cfg, max_len):
        super().__init__()
        d = cfg.d
        self.position_type = cfg.position
        self.max_len = max_len
        self.token = nn.Embedding(VOCAB, d)
        if cfg.position == "learned":
            self.pos = nn.Embedding(max_len, d)
        else:
            pe = sinusoidal_positions(max_len, d)
            # Keep positional and token magnitudes comparable if
            # deliberately testing small BERT-style token initialization.
            if cfg.init == "bert":
                pe = pe * 0.02
            self.register_buffer("fixed_pos", pe, persistent=False)

        self.emb_norm = nn.LayerNorm(d, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.heads,
                dim_feedforward=4 * d,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=cfg.norm_first,
                layer_norm_eps=cfg.layer_norm_eps,
            )
            for _ in range(cfg.layers)
        ])
        self.final_norm = (
            nn.LayerNorm(d, eps=cfg.layer_norm_eps)
            if cfg.norm_first else nn.Identity()
        )
        self.pooler = nn.Linear(d, d)
        self.out = nn.Linear(d, 10)
        if cfg.init == "bert":
            self.apply(self.bert_init)
        # Otherwise retain the standard PyTorch initialization.

    @staticmethod
    def bert_init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            nn.init.normal_(m.in_proj_weight, mean=0.0, std=0.02)
            if m.in_proj_bias is not None:
                nn.init.zeros_(m.in_proj_bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        cls = torch.full(
            (x.size(0), 1), CLS, dtype=x.dtype, device=x.device
        )
        x = torch.cat((cls, x), dim=1)
        length = x.size(1)
        if length > self.max_len:
            raise ValueError(f"Sequence length {length} exceeds {self.max_len}")
        if self.position_type == "learned":
            pos = self.pos(torch.arange(length, device=x.device))
        else:
            pos = self.fixed_pos[:length]
        h = self.dropout(self.emb_norm(self.token(x) + pos))
        # All examples in a batch have the same number of operations.
        # No causal mask and no padding mask are necessary.
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        return self.out(self.dropout(torch.tanh(self.pooler(h[:, 0]))))


def summarize(conf, ce):
    n = int(conf.sum())
    true = conf.sum(1)
    pred = conf.sum(0)
    return dict(
        n=n,
        accuracy=float(conf.diag().sum()) / n,
        ce=float(ce),
        majority=float(true.max()) / n,
        distinct=int((pred > 0).sum()),
        true_hist=true.tolist(),
        pred_hist=pred.tolist(),
        per_class_acc=[
            float(conf[i, i]) / int(true[i]) if true[i] else None
            for i in range(10)
        ],
        confusion=conf.tolist(),
    )


@torch.no_grad()
def evaluate(model, tests, device, batch):
    was_training = model.training
    model.eval()
    result = {}
    try:
        for n, (x, y) in tests.items():
            loss = torch.zeros((), device=device)
            conf = torch.zeros(100, dtype=torch.long, device=device)
            for i in range(0, len(y), batch):
                xb = x[i:i + batch].to(device)
                yb = y[i:i + batch].to(device)
                logits = model(xb)
                pred = logits.argmax(dim=-1)
                loss += F.cross_entropy(logits, yb, reduction="sum")
                conf += torch.bincount(yb * 10 + pred, minlength=100)
            result[n] = summarize(
                conf.cpu().reshape(10, 10), loss.item() / len(y)
            )
    finally:
        model.train(was_training)
    return result


@torch.no_grad()
def probe_one_op(model, table, device, batch):
    was_training = model.training
    model.eval()
    try:
        x, y = table
        correct = []
        loss = 0.0
        for i in range(0, len(y), batch):
            xb = x[i:i + batch].to(device)
            yb = y[i:i + batch].to(device)
            logits = model(xb)
            correct.append((logits.argmax(-1) == yb).cpu())
            loss += F.cross_entropy(logits, yb, reduction="sum").item()
        ok = torch.cat(correct)
        by_op = [float(ok[100 * i:100 * (i + 1)].sum()) / 100 for i in range(3)]
        count = int(ok.sum())
        return dict(
            accuracy=count / 300,
            correct=count,
            ce=loss / 300,
            per_op=dict(zip(OP_NAMES, by_op)),
        )
    finally:
        model.train(was_training)


@torch.no_grad()
def check_batch_independence(model, table, device):
    """A prediction must not depend on the other examples in its batch."""
    was_training = model.training
    model.eval()
    try:
        x = table[0].to(device)
        # Distinct samples, all with the same sequence length.
        a = model(x[:1])
        b = model(x[[0, 131, 245]])[:1]
        if a.shape != (1, 10) or b.shape != (1, 10):
            raise RuntimeError("Incorrect classifier shape")
        diff = (a - b).abs().max().item()
        if not torch.allclose(a, b, atol=1e-4, rtol=1e-4):
            raise RuntimeError(
                f"Batch dependence detected: max logit difference {diff:g}"
            )
        if not torch.isfinite(a).all():
            raise RuntimeError("Non-finite initial logits")
        return diff
    finally:
        model.train(was_training)


def avg(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else None


def fmt(v, pct=False):
    if v is None:
        return "  --  "
    return f"{100 * v:6.2f}%" if pct else f"{v:.4f}"


def duration(sec):
    return time.strftime("%H:%M:%S", time.gmtime(max(0, sec)))


def show(r):
    print("\n" + "=" * 88)
    print(
        f"STEP {r['step']:,}/{r['updates']:,} | "
        f"{r['examples']:,} examples | elapsed {duration(r['elapsed'])} | "
        f"ETA {duration(r['eta'])}"
    )
    print(
        f"Active training lengths: {r['ops_min']}..{r['active_max']} "
        f"of {r['planned_max']} | "
        f"mastery streak: {r['mastery_streak']}/{r['promotion_patience']}"
    )
    print(
        f"LR {r['lr']:.2e} | {r['examples_per_sec']:.0f} examples/s (train) | "
        f"grad norm {r['grad_norm']:.3f} | "
        f"clipped {100 * r['clip_fraction']:.1f}% | AMP skipped {r['amp_skipped']}"
    )
    if r["vram_peak_reserved_mib"] is not None:
        print(
            f"VRAM peak allocated / reserved: "
            f"{r['vram_peak_allocated_mib']:.0f} / "
            f"{r['vram_peak_reserved_mib']:.0f} MiB"
        )
    print(
        f"TRAIN acc {fmt(r['train_acc'], True)} CE {fmt(r['train_ce'])} | "
        f"seen-length val {fmt(r['seen_acc'], True)} | "
        f"planned-ID val {fmt(r['id_acc'], True)} | "
        f"OOD {fmt(r['ood_acc'], True)} | best planned-ID {fmt(r['best_id'], True)}"
    )
    p = r["one_op_table"]
    print(
        f"EXACT one-op table: {p['correct']}/300 ({100 * p['accuracy']:.2f}%) | "
        + " | ".join(f"{op}: {100 * v:.1f}%" for op, v in p["per_op"].items())
    )
    print("-" * 88)
    print(
        f"{'ops':>3} {'split':>7} {'train acc':>10} "
        f"{'val/test acc':>13} {'CE':>8} {'majority':>9} {'classes':>8}"
    )
    for n, v in r["eval"].items():
        tr = r["train_by_ops"].get(n, {})
        print(
            f"{n:>3} {v['split']:>7} {fmt(tr.get('accuracy'), True):>10} "
            f"{fmt(v['accuracy'], True):>13} {v['ce']:8.4f} "
            f"{fmt(v['majority'], True):>9} {v['distinct']:>5}/10"
        )
    print("-" * 88)
    print("digit               " + " ".join(f"{i:>6}" for i in range(10)))
    for split in ("ID", "PENDING", "OOD"):
        rows = [v for v in r["eval"].values() if v["split"] == split]
        if rows:
            for k, label in (("true_hist", "true"), ("pred_hist", "pred")):
                hist = [sum(v[k][i] for v in rows) for i in range(10)]
                tot = sum(hist)
                print(
                    f"{split:>7} {label:<10}" +
                    " ".join(f"{100 * c / tot:5.1f}%" for c in hist)
                )
    if r["promote"]:
        print(f"MASTERED: next training length = {r['active_max'] + 1}")
    print("=" * 88, flush=True)


def validate_config(a):
    if a.mode not in ("sanity", "curriculum", "mixed"):
        raise ValueError("mode: sanity / curriculum / mixed")
    if a.position not in ("sinusoidal", "learned"):
        raise ValueError("Invalid positional encoding")
    if a.init not in ("torch", "bert"):
        raise ValueError("Invalid initialization")
    if a.schedule not in ("constant", "cosine"):
        raise ValueError("Invalid schedule")
    if not (
            0 <= a.ops_min <= a.ops_max
            and a.updates > 0 and a.sanity_updates > 0
            and a.batch > 0 and a.eval_batch > 0
            and a.every > 0 and a.n_test > 0
            and a.layers > 0 and a.heads > 0 and a.d > 0
            and a.d % a.heads == 0
            and a.lr > 0 and a.weight_decay >= 0
            and a.warmup >= 0 and a.clip > 0
            and 0 <= a.dropout < 1 and a.layer_norm_eps > 0
            and 0 < a.promotion_acc <= 1 and a.promotion_patience > 0
            and a.test_ops and min(a.test_ops) >= 0
    ):
        raise ValueError("Invalid configuration")


def main(config):
    validate_config(config)
    # The fixed-table test deliberately turns off regularization and
    # mixed precision; it isolates basic optimization correctness.
    if config.mode == "sanity":
        a = replace(
            config, ops_min=1, ops_max=1, test_ops=(1,), batch=300,
            updates=config.sanity_updates, dropout=0.0,
            weight_decay=0.0, amp=False, schedule="constant",
            warmup=min(config.warmup, 100),
        )
    else:
        a = config

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if a.device == "auto" else a.device
    )
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    trng = random.Random(12345)
    test_ops = sorted(set(a.test_ops) | set(range(a.ops_min, a.ops_max + 1)))
    tests = {n: tasks(a.n_test, n, trng) for n in test_ops}
    table = one_op_table()
    fixed = tuple(t.to(device) for t in table) if a.mode == "sanity" else None
    max_len = max(128, 4 * max(a.ops_max, *test_ops) + 2)
    model = BertArith(a, max_len).to(device)
    batch_diff = check_batch_independence(model, table, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    amp = device.type == "cuda" and a.amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    active_max = a.ops_min if a.mode == "curriculum" else a.ops_max
    n_params = sum(p.numel() for p in model.parameters())

    # Keep the original run intact and separate diagnostic modes.
    out = Path(a.out) / a.mode
    out.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(a) | dict(
        resolved_device=str(device), resolved_amp=amp,
        params=n_params, max_len=max_len, eval_ops=test_ops,
        initial_batch_independence_max_diff=batch_diff,
    )
    (out / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    print("=" * 88)
    print("BERT-ARITH v2 | final-answer supervision | bidirectional encoder | mod 10")
    print(f"Mode: {a.mode} | Device: {device} | AMP: {amp} | Parameters: {n_params:,}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / 2 ** 20:.0f} MiB")
        torch.cuda.reset_peak_memory_stats(device)
    print(
        f"Model: {a.layers} independent layers, d={a.d}, heads={a.heads}, "
        f"FFN={4 * a.d}, dropout={a.dropout}, "
        f"pre-LN={a.norm_first}, pos={a.position}, init={a.init}"
    )
    print(
        f"Train: {a.ops_min}..{a.ops_max} ops | active max={active_max} | "
        f"batch={a.batch} | {a.updates:,} updates"
    )
    print(f"Batch-independence test: max initial logit diff={batch_diff:.3g}")
    if a.mode == "sanity":
        print("Fixed table: exactly 300 unique expressions; no dropout, decay, AMP.")
    elif a.mode == "curriculum":
        print(
            f"Curriculum promotion: all seen validation lengths >= "
            f"{100 * a.promotion_acc:.1f}% for {a.promotion_patience} evaluations; "
            f"exact one-op table required={a.require_exact_one_op}."
        )
    print("=" * 88, flush=True)

    best = None
    start = time.monotonic()
    interval_start = start
    stats = torch.zeros((a.ops_max - a.ops_min + 1, 3), device=device)
    grad_sum = torch.zeros((), device=device)
    clipped = torch.zeros((), device=device)
    skipped = 0
    last_scale = scaler.get_scale() if amp else 1.0
    examples = 0
    streak = 0
    mastery_reached = False
    stop_reason = "update budget reached"

    fields = [
        "step", "examples", "active_max", "split", "ops", "accuracy",
        "ce", "majority", "distinct", "train_acc", "train_ce", "train_n",
        "lr", "id_acc", "seen_acc", "ood_acc", "one_op_table_acc",
        "examples_per_sec", "grad_norm", "clip_fraction",
        "vram_peak_allocated_mib", "vram_peak_reserved_mib",
    ]

    def checkpoint(step, name, score):
        torch.save(
            dict(
                model=model.state_dict(), optimizer=opt.state_dict(),
                scaler=scaler.state_dict(), config=config_dict,
                max_len=max_len, step=step, val_accuracy=score,
                active_max=active_max, mastery_streak=streak,
                rng_state=rng.getstate(), torch_rng_state=torch.get_rng_state(),
                cuda_rng_state=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            ),
            out / name,
        )

    model.train()
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as jf, \
            (out / "metrics.csv").open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fields)
        writer.writeheader()
        for step in range(a.updates + 1):
            lr = 0.0
            if step:
                warm = min(1.0, step / max(1, a.warmup))
                progress = max(0.0, (step - a.warmup) / max(1, a.updates - a.warmup))
                lr = a.lr * warm
                if a.schedule == "cosine" and step > a.warmup:
                    lr *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
                for group in opt.param_groups:
                    group["lr"] = lr

                n = rng.randint(a.ops_min, active_max)
                x, y = fixed if fixed is not None else tasks(a.batch, n, rng, device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                scaler.step(opt)
                scaler.update()
                if amp:
                    scale = scaler.get_scale()
                    skipped += int(scale < last_scale)
                    last_scale = scale
                with torch.no_grad():
                    s = stats[n - a.ops_min]
                    s[0] += loss.detach() * len(y)
                    s[1] += (logits.detach().argmax(-1) == y).sum()
                    s[2] += len(y)
                    grad_sum += torch.nan_to_num(
                        grad_norm.detach(), nan=0.0, posinf=0.0, neginf=0.0
                    )
                    clipped += (grad_norm.detach() > a.clip)
                examples += len(y)

            if step and step % a.every != 0 and step != a.updates:
                continue
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            interval_time = time.monotonic() - interval_start if step else 0.0
            values = stats.cpu().tolist()
            by_ops = {
                n: dict(ce=v[0] / v[2], accuracy=v[1] / v[2], n=int(v[2]))
                for n, v in zip(range(a.ops_min, a.ops_max + 1), values) if v[2]
            }
            seen = sum(v[2] for v in values)
            result = evaluate(model, tests, device, a.eval_batch)
            probe = probe_one_op(model, table, device, a.eval_batch)
            for n, v in result.items():
                if a.ops_min <= n <= active_max:
                    v["split"] = "ID"
                elif active_max < n <= a.ops_max:
                    v["split"] = "PENDING"
                else:
                    v["split"] = "OOD"
            id_rows = [v for n, v in result.items() if a.ops_min <= n <= a.ops_max]
            seen_rows = [v for n, v in result.items() if a.ops_min <= n <= active_max]
            ood_rows = [v for v in result.values() if v["split"] == "OOD"]
            id_acc, seen_acc, ood_acc = (
                avg(id_rows, "accuracy"), avg(seen_rows, "accuracy"),
                avg(ood_rows, "accuracy"),
            )

            if a.mode == "sanity":
                mastered = probe["correct"] == 300
            else:
                mastered = all(v["accuracy"] >= a.promotion_acc for v in seen_rows)
                if a.require_exact_one_op and a.ops_min <= 1 <= active_max:
                    mastered = mastered and probe["correct"] == 300
            if step:
                streak = streak + 1 if mastered else 0
            promote = (
                    a.mode == "curriculum" and active_max < a.ops_max
                    and streak >= a.promotion_patience
            )
            mastery_reached = (
                    active_max == a.ops_max and streak >= a.promotion_patience
            )
            if best is None or id_acc > best:
                best = id_acc
                checkpoint(step, "best.pt", best)

            elapsed = time.monotonic() - start
            batches = seen / a.batch if seen else 0.0
            record = dict(
                step=step, updates=a.updates, examples=examples, lr=lr,
                elapsed=elapsed,
                eta=elapsed / step * (a.updates - step) if step else 0.0,
                ops_min=a.ops_min, active_max=active_max, planned_max=a.ops_max,
                mastery_streak=streak, promotion_patience=a.promotion_patience,
                promote=promote,
                examples_per_sec=seen / max(interval_time, 1e-9),
                train_acc=sum(v[1] for v in values) / seen if seen else None,
                train_ce=sum(v[0] for v in values) / seen if seen else None,
                grad_norm=grad_sum.item() / max(1.0, batches),
                clip_fraction=clipped.item() / max(1.0, batches),
                amp_skipped=skipped,
                id_acc=id_acc, seen_acc=seen_acc, ood_acc=ood_acc,
                id_ce=avg(id_rows, "ce"), seen_ce=avg(seen_rows, "ce"),
                ood_ce=avg(ood_rows, "ce"),
                one_op_table=probe, best_id=best,
                train_by_ops=by_ops, eval=result,
                vram_peak_allocated_mib=(
                    torch.cuda.max_memory_allocated(device) / 2 ** 20
                    if device.type == "cuda" else None
                ),
                vram_peak_reserved_mib=(
                    torch.cuda.max_memory_reserved(device) / 2 ** 20
                    if device.type == "cuda" else None
                ),
            )
            show(record)
            jf.write(json.dumps(record) + "\n")
            jf.flush()
            for n, v in result.items():
                tr = by_ops.get(n, {})
                writer.writerow(dict(
                    step=step, examples=examples, active_max=active_max,
                    split=v["split"], ops=n, accuracy=v["accuracy"],
                    ce=v["ce"], majority=v["majority"], distinct=v["distinct"],
                    train_acc=tr.get("accuracy"), train_ce=tr.get("ce"),
                    train_n=tr.get("n"), lr=lr,
                    id_acc=id_acc, seen_acc=seen_acc, ood_acc=ood_acc,
                    one_op_table_acc=probe["accuracy"],
                    **{k: record[k] for k in (
                        "examples_per_sec", "grad_norm", "clip_fraction",
                        "vram_peak_allocated_mib", "vram_peak_reserved_mib",
                    )},
                ))
            cf.flush()
            checkpoint(step, "last.pt", id_acc)
            if mastery_reached and (a.mode == "sanity" or a.stop_when_mastered):
                stop_reason = "fixed table mastered" if a.mode == "sanity" else "curriculum mastered"
                break
            if promote:
                active_max += 1
                streak = 0
            stats.zero_()
            grad_sum.zero_()
            clipped.zero_()
            skipped = 0
            interval_start = time.monotonic()

    if a.mode == "sanity" and not mastery_reached:
        print("SANITY NOT PASSED: investigate before increasing model/lengths.")
    elif a.mode == "curriculum" and active_max < a.ops_max:
        print(f"CURRICULUM STOPPED at length {active_max}: level not yet mastered.")
    print(
        f"Finished: {stop_reason}. Best planned-ID accuracy: {100 * best:.2f}%. "
        f"Logs and checkpoints: {out}",
        flush=True,
    )


if __name__ == "__main__":
    main(CONFIG)
