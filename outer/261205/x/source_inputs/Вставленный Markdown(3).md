```
"""Full factorial ablation of the original BERT-ARITH experiment.

Run: python bert_arith_ablation.py
Requires Python >=3.9 and PyTorch >=2.3. No dataset downloads.
All settings are below; no command-line arguments.

The five switches reproduce the methodological differences between
the old and the successful v2 model. All runs use final-answer labels
only, the same arithmetic task, the same validation data, and exactly
5000 update attempts by default. No intermediate arithmetic supervision.

Changing the seed list or narrowing FACTOR_VALUES reuses compatible
completed experiments. A different training configuration uses a new
study directory. Partial cases are rerun; completed cases are skipped.
"""
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median
import csv
import gc
import hashlib
import json
import math
import random
import time
import traceback

import torch
from torch import nn
from torch.nn import functional as F


# ================================================================
# Settings
# ================================================================
@dataclass(frozen=True)
class Config:
    steps: int = 5_000           # PER combination, not total
    seeds: tuple = (0,)          # Set (0, 1, 2) for replication
    batch: int = 128
    eval_batch: int = 128
    eval_every: int = 250
    n_test: int = 500
    validation_seed: int = 12345
    ops_min: int = 1
    ops_max: int = 6
    test_ops: tuple = tuple(range(1, 11))
    promotion_acc: float = 0.99
    promotion_patience: int = 2
    require_exact_one_op: bool = True

    d: int = 128
    heads: int = 4
    layers: int = 6
    dropout: float = 0.1
    max_len: int = 128

    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 500
    clip: float = 1.0
    device: str = "auto"
    amp: bool = True
    save_models: bool = False
    skip_completed: bool = True
    out: str = "runs/bert_arith_ablation"


CONFIG = Config()

# Each tuple is the set of values to test. False = original,
# True = change. Keep both for the complete 2**5 factorial.
# Example: change eps to (False,) for 16 combinations.
FACTOR_VALUES = {
    "sinusoidal": (False, True),   # P: learned / fixed sin-cos
    "curriculum": (False, True),   # C: mixed 1..6 / adaptive progression
    "pre_ln": (False, True),       # N: Post-LN / Pre-LN + final LN
    "torch_init": (False, True),   # I: BERT std=.02 / PyTorch defaults
    "large_eps": (False, True),    # E: epsilon 1e-12 / 1e-5
}
FACTOR_NAMES = tuple(FACTOR_VALUES)
FACTOR_LETTERS = ("P", "C", "N", "I", "E")
FORMAT_VERSION = 1

PLUS, LP, RP, CLS, VOCAB = 11, 14, 15, 16, 32
OP_NAMES = ("+", "-", "*")


@dataclass(frozen=True)
class Variant:
    sinusoidal: bool
    curriculum: bool
    pre_ln: bool
    torch_init: bool
    large_eps: bool

    @property
    def bits(self):
        return tuple(getattr(self, k) for k in FACTOR_NAMES)

    @property
    def name(self):
        return "".join(f"{p}{int(b)}" for p, b in zip(FACTOR_LETTERS, self.bits))

    @property
    def eps(self):
        return 1e-5 if self.large_eps else 1e-12

    @property
    def position_amplitude(self):
        # The position-only test uses RMS=.02 with the old small
        # embeddings; torch-init + sin/cos uses amplitude 1 as in v2.
        # This keeps positional and token scales comparable.
        return 1.0 if self.torch_init else 0.02 * math.sqrt(2.0)


# ================================================================
# Exact original arithmetic task
# ================================================================
def operation(op, a, b):
    if op == 0:
        return (a + b) % 10
    if op == 1:
        return (a - b) % 10
    return (a * b) % 10


def gen_expr(n_ops, rng):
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
    # All 300 distinct expressions, grouped by operation.
    # Diagnostic table, not a held-out set of unique expressions.
    xs, ys = [], []
    for op in range(3):
        for a in range(10):
            for b in range(10):
                xs.append([LP, a + 1, PLUS + op, b + 1, RP])
                ys.append(operation(op, a, b))
    if len(set(map(tuple, xs))) != 300:
        raise RuntimeError("Invalid one-operation table")
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


class TaskStreams:
    """Matched per-length random streams, independent of model settings."""
    def __init__(self, cfg, seed, device):
        self.cfg = cfg
        self.device = device
        self.length_rng = random.Random(seed)
        self.example_rngs = {
            n: random.Random(seed + 1_000_003 * (n + 1) + 137)
            for n in range(cfg.ops_min, cfg.ops_max + 1)
        }

    def next(self, active_max):
        n = self.length_rng.randint(self.cfg.ops_min, active_max)
        x, y = tasks(self.cfg.batch, n, self.example_rngs[n], self.device)
        return n, x, y


# ================================================================
# Baseline architecture with five independent switches
# ================================================================
class BertArith(nn.Module):
    def __init__(self, cfg, variant, max_len):
        super().__init__()
        d = cfg.d
        # Always allocate the old positional table before constructing
        # the blocks. At the same init setting, switching position type
        # does not perturb the random initialization of the other layers.
        self.token = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d)
        self.emb_norm = nn.LayerNorm(d, eps=variant.eps)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.heads,
                dim_feedforward=4 * d,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=variant.pre_ln,
                layer_norm_eps=variant.eps,
            )
            for _ in range(cfg.layers)
        ])
        self.final_norm = (
            nn.LayerNorm(d, eps=variant.eps)
            if variant.pre_ln else nn.Identity()
        )
        self.pooler = nn.Linear(d, d)
        self.out = nn.Linear(d, 10)
        if not variant.torch_init:
            self.apply(self.bert_init)
        if variant.sinusoidal:
            self.freeze_sinusoidal(max_len, d, variant.position_amplitude)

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

    @torch.no_grad()
    def freeze_sinusoidal(self, max_len, d, amplitude):
        w = self.pos.weight
        p = torch.arange(max_len, device=w.device, dtype=w.dtype).unsqueeze(1)
        inv = torch.exp(
            torch.arange(0, d, 2, device=w.device, dtype=w.dtype)
            * (-math.log(10_000.0) / d)
        )
        phase = p * inv
        pe = torch.empty_like(w)
        pe[:, 0::2] = phase.sin()
        pe[:, 1::2] = phase[:, : d // 2].cos()
        w.copy_(pe * amplitude)
        w.requires_grad_(False)

    def forward(self, x):
        cls = torch.full(
            (x.size(0), 1), CLS, dtype=x.dtype, device=x.device
        )
        x = torch.cat((cls, x), dim=1)
        p = torch.arange(x.size(1), device=x.device)
        h = self.dropout(self.emb_norm(self.token(x) + self.pos(p)))
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        return self.out(self.dropout(torch.tanh(self.pooler(h[:, 0]))))


# ================================================================
# Evaluation
# ================================================================
@torch.no_grad()
def evaluate(model, data, batch):
    was_training = model.training
    model.eval()
    result = {}
    try:
        for n, (x, y) in data.items():
            n_correct = torch.zeros((), dtype=torch.long, device=y.device)
            loss = torch.zeros((), dtype=torch.float32, device=y.device)
            hist = torch.zeros(10, dtype=torch.long, device=y.device)
            for i in range(0, len(y), batch):
                z = model(x[i:i + batch])
                target = y[i:i + batch]
                pred = z.argmax(-1)
                n_correct += (pred == target).sum()
                loss += F.cross_entropy(z, target, reduction="sum")
                hist += torch.bincount(pred, minlength=10)
            result[n] = dict(
                accuracy=n_correct.item() / len(y),
                ce=loss.item() / len(y),
                classes=int((hist > 0).sum().item()),
                pred_hist=hist.cpu().tolist(),
            )
    finally:
        model.train(was_training)
    return result


@torch.no_grad()
def probe_one_op(model, table, batch):
    was_training = model.training
    model.eval()
    try:
        x, y = table
        matches, loss = [], 0.0
        for i in range(0, len(y), batch):
            z = model(x[i:i + batch])
            target = y[i:i + batch]
            matches.append((z.argmax(-1) == target).cpu())
            loss += F.cross_entropy(z, target, reduction="sum").item()
        ok = torch.cat(matches)
        count = int(ok.sum())
        return dict(
            count=count,
            accuracy=count / 300,
            ce=loss / 300,
            per_op={
                op: int(ok[100 * i:100 * (i + 1)].sum()) / 100
                for i, op in enumerate(OP_NAMES)
            },
        )
    finally:
        model.train(was_training)


def average(eval_result, sizes, metric):
    values = [eval_result[n][metric] for n in sizes if n in eval_result]
    return mean(values) if values else None


def pct(x):
    return "--" if x is None else f"{100*x:6.2f}%"


def hms(seconds):
    return time.strftime("%H:%M:%S", time.gmtime(max(0, seconds)))


# ================================================================
# Training and resume
# ================================================================
def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path, rows, fieldnames):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})
    tmp.replace(path)


def study_signature(cfg):
    # Factor selection and seed list can be extended without
    # invalidating completed compatible cases.
    d = asdict(cfg)
    for k in ("seeds", "out", "skip_completed", "save_models"):
        d.pop(k)
    d["format_version"] = FORMAT_VERSION
    return hashlib.sha256(
        json.dumps(d, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def validate(cfg):
    if not (
        cfg.steps > 0 and cfg.eval_every > 0 and cfg.batch > 0
        and cfg.eval_batch > 0 and cfg.n_test > 0
        and 1 <= cfg.ops_min <= cfg.ops_max
        and cfg.d > 0 and cfg.heads > 0 and cfg.d % cfg.heads == 0
        and cfg.layers > 0 and 0 <= cfg.dropout < 1
        and cfg.lr > 0 and cfg.weight_decay >= 0
        and cfg.warmup >= 0 and cfg.clip > 0
        and 0 < cfg.promotion_acc <= 1 and cfg.promotion_patience > 0
        and cfg.test_ops and min(cfg.test_ops) >= 0
        and cfg.seeds and len(set(cfg.seeds)) == len(cfg.seeds)
    ):
        raise ValueError("Invalid settings")
    if set(FACTOR_VALUES) != set(FACTOR_NAMES):
        raise ValueError("Invalid factors")
    for v in FACTOR_VALUES.values():
        if not v or any(type(x) is not bool for x in v) or len(set(v)) != len(v):
            raise ValueError("Every factor requires distinct bool values")


def case_plan(cfg):
    variants = [
        Variant(*bits) for bits in product(*(FACTOR_VALUES[k] for k in FACTOR_NAMES))
    ]
    # Baseline, single changes (especially curriculum-only), all-on,
    # then the remaining combinations. The first results are useful.
    single_order = {
        (False, True, False, False, False): 0,
        (True, False, False, False, False): 1,
        (False, False, True, False, False): 2,
        (False, False, False, True, False): 3,
        (False, False, False, False, True): 4,
    }
    def order(v):
        n = sum(v.bits)
        if n == 0:
            return (0, 0, v.bits)
        if n == 1:
            return (1, single_order[v.bits], v.bits)
        if n == len(FACTOR_NAMES):
            return (2, 0, v.bits)
        return (3, n, v.bits)
    variants.sort(key=order)
    return [(v, s) for s in cfg.seeds for v in variants]


def case_directory(root, variant, seed):
    return root / f"{variant.name}_seed{seed}"


def run_case(cfg, variant, seed, data, table, device, path, signature):
    path.mkdir(parents=True, exist_ok=True)
    max_len = max(cfg.max_len, 4 * max(cfg.ops_max, *cfg.test_ops) + 2)
    torch.manual_seed(seed)
    model = BertArith(cfg, variant, max_len).to(device)
    # The frozen positional parameter is harmless, but keep it out of
    # the optimizer to make the fixed-position experiment explicit.
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    amp = device.type == "cuda" and cfg.amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    streams = TaskStreams(cfg, seed, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    active_max = cfg.ops_min if variant.curriculum else cfg.ops_max
    streak = 0
    first_perfect = None
    best_table = 0.0
    best_id = 0.0
    promotions = []
    train_examples = {n: 0 for n in range(cfg.ops_min, cfg.ops_max + 1)}
    amp_skips = 0
    before = time.monotonic()
    stats = torch.zeros(4, device=device)  # CE sum, correct, examples, clip count
    interval_batches = 0
    last_scale = scaler.get_scale() if amp else 1.0
    planned = tuple(range(cfg.ops_min, cfg.ops_max + 1))
    ood_sizes = tuple(n for n in data if n not in planned)
    case_meta = dict(
        signature=signature, seed=seed, variant=asdict(variant),
        steps=cfg.steps, active_max=active_max, status="running",
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    atomic_json(path / "case.json", case_meta)
    history_path = path / "history.jsonl"
    if history_path.exists():
        # Preserve an interrupted run; the new run starts from scratch.
        history_path.replace(path / f"history_{time.time_ns()}.jsonl")

    print(
        f"\n{variant.name} | seed={seed} | "
        f"position={'sin-cos' if variant.sinusoidal else 'learned'} | "
        f"{'curriculum' if variant.curriculum else 'mixed'} | "
        f"{'Pre-LN' if variant.pre_ln else 'Post-LN'} | "
        f"init={'torch' if variant.torch_init else 'bert'} | eps={variant.eps:g}",
        flush=True,
    )
    model.train()
    with history_path.open("w", encoding="utf-8") as log:
        final = None
        for step in range(1, cfg.steps + 1):
            lr = cfg.lr * min(1.0, step / max(1, cfg.warmup))
            for group in opt.param_groups:
                group["lr"] = lr

            n, x, y = streams.next(active_max)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            if amp:
                scale = scaler.get_scale()
                amp_skips += int(scale < last_scale)
                last_scale = scale

            with torch.no_grad():
                stats[0] += loss.detach() * len(y)
                stats[1] += (logits.detach().argmax(-1) == y).sum()
                stats[2] += len(y)
                stats[3] += (grad.detach() > cfg.clip)
            interval_batches += 1
            train_examples[n] += len(y)

            if step % cfg.eval_every and step != cfg.steps:
                continue
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            # OOD is never used to select training lengths. Evaluate
            # it at the end only, to keep all 32 cases shorter.
            ev_data = data if step == cfg.steps else {n: data[n] for n in planned}
            ev = evaluate(model, ev_data, cfg.eval_batch)
            probe = probe_one_op(model, table, cfg.eval_batch)
            if probe["count"] == 300 and first_perfect is None:
                first_perfect = step
            best_table = max(best_table, probe["accuracy"])
            id_acc = average(ev, planned, "accuracy")
            best_id = max(best_id, id_acc)
            seen_lengths = range(cfg.ops_min, active_max + 1)
            seen_acc = average(ev, seen_lengths, "accuracy")
            mastered = all(ev[n]["accuracy"] >= cfg.promotion_acc for n in seen_lengths)
            if cfg.require_exact_one_op and cfg.ops_min <= 1 <= active_max:
                mastered = mastered and probe["count"] == 300
            streak = streak + 1 if mastered else 0
            promote = (
                variant.curriculum and active_max < cfg.ops_max
                and streak >= cfg.promotion_patience and step < cfg.steps
            )
            # Report the actual lengths seen before any promotion.
            ss = stats.cpu().tolist()
            record = dict(
                step=step,
                active_max=active_max,
                train_acc=ss[1]/ss[2],
                train_ce=ss[0]/ss[2],
                clip_fraction=ss[3]/interval_batches,
                amp_skips=amp_skips,
                id_acc=id_acc,
                id_ce=average(ev, planned, "ce"),
                seen_acc=seen_acc,
                ood_acc=average(ev, ood_sizes, "accuracy"),
                ood_ce=average(ev, ood_sizes, "ce"),
                one_op=probe,
                eval=ev,
                elapsed=time.monotonic()-before,
                train_examples=dict(train_examples),
                promote=promote,
            )
            if (
                not math.isfinite(record["train_ce"])
                or not math.isfinite(probe["ce"])
                or any(not math.isfinite(v["ce"]) for v in ev.values())
            ):
                # Do not spend the full budget on a numerically failed run.
                raise RuntimeError(f"Non-finite loss at step {step}")
            final = record
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            per_len = " ".join(f"{n}:{100*ev[n]['accuracy']:.1f}" for n in planned)
            print(
                f"  {step:5d}/{cfg.steps} | "
                f"active={active_max} | "
                f"table={probe['count']:3d}/300 | "
                f"ID {pct(id_acc)} | "
                f"train {pct(record['train_acc'])} | "
                f"val[{per_len}] | {hms(record['elapsed'])}",
                flush=True,
            )
            if promote:
                promotions.append(dict(step=step, next_max=active_max + 1))
                active_max += 1
                streak = 0
                print(f"  -> next training length: {active_max}", flush=True)
            stats.zero_()
            interval_batches = 0

    if final is None or final["step"] != cfg.steps:
        raise RuntimeError("Incomplete update budget")
    result = case_meta | dict(
        status="completed", steps_done=cfg.steps,
        active_max=final["active_max"], seconds=time.monotonic()-before,
        final=final, best_one_op_acc=best_table, best_id_acc=best_id,
        first_perfect_step=first_perfect, promotions=promotions,
        peak_vram_mib=(
            torch.cuda.max_memory_allocated(device)/2**20
            if device.type == "cuda" else None
        ),
    )
    if cfg.save_models:
        torch.save(dict(
            model=model.state_dict(), variant=asdict(variant),
            config=asdict(cfg), seed=seed, result=result
        ), path/"model.pt")
    atomic_json(path/"result.json", result)
    del model, opt, scaler, streams
    return result


# ================================================================
# Matched factorial comparisons
# ================================================================
METRICS = ("one_op", "ops2", "id", "ood")


def metric(result, name):
    f = result["final"]
    if name == "one_op":
        return f["one_op"]["accuracy"]
    if name == "ops2":
        return f["eval"].get("2", f["eval"].get(2, {})).get("accuracy")
    if name == "id":
        return f["id_acc"]
    if name == "ood":
        return f["ood_acc"]
    raise ValueError(name)


def indexed_results(results):
    return {
        (r["seed"], tuple(bool(r["variant"][k]) for k in FACTOR_NAMES)): r
        for r in results if r["status"] == "completed"
    }


def factor_effects(results):
    """Mean of matched on-minus-off differences, in percentage points."""
    R = indexed_results(results)
    rows = []
    for j, factor in enumerate(FACTOR_NAMES):
        for name in METRICS:
            diffs = []
            for (seed, bits), a in R.items():
                if bits[j]:
                    continue
                b = R.get((seed, bits[:j] + (True,) + bits[j+1:]))
                if b is None:
                    continue
                x, y = metric(a, name), metric(b, name)
                if x is not None and y is not None:
                    diffs.append(100*(y-x))
            if diffs:
                rows.append(dict(
                    factor=factor, metric=name, matched_pairs=len(diffs),
                    mean_pp=mean(diffs), median_pp=median(diffs),
                    min_pp=min(diffs), max_pp=max(diffs),
                    improved=sum(v > 0 for v in diffs),
                    tied=sum(v == 0 for v in diffs),
                    worsened=sum(v < 0 for v in diffs),
                ))
    return rows


def interaction_effects(results):
    """Mean difference of differences for paired switches."""
    R = indexed_results(results)
    rows = []
    for i, j in combinations(range(len(FACTOR_NAMES)), 2):
        for name in METRICS:
            diffs = []
            for (seed, bits), a in R.items():
                if bits[i] or bits[j]:
                    continue
                def get(x, y):
                    b = list(bits)
                    b[i], b[j] = x, y
                    r = R.get((seed, tuple(b)))
                    return None if r is None else metric(r, name)
                z00, z10, z01, z11 = (get(x,y) for x,y in ((False,False),(True,False),(False,True),(True,True)))
                if None not in (z00,z10,z01,z11):
                    diffs.append(100*(z11-z10-z01+z00))
            if diffs:
                rows.append(dict(
                    factor_a=FACTOR_NAMES[i], factor_b=FACTOR_NAMES[j],
                    metric=name, matched_quartets=len(diffs),
                    mean_interaction_pp=mean(diffs),
                    min_pp=min(diffs), max_pp=max(diffs),
                ))
    return rows


def summary_row(r, sizes):
    v = Variant(**r["variant"])
    f = r["final"]
    row = dict(
        case=v.name, seed=r["seed"], **r["variant"],
        changes=sum(v.bits), steps=r["steps_done"],
        active_max=r["active_max"],
        one_op_pct=100*f["one_op"]["accuracy"],
        best_one_op_pct=100*r["best_one_op_acc"],
        first_perfect_step=r["first_perfect_step"],
        plus_pct=100*f["one_op"]["per_op"]["+"],
        minus_pct=100*f["one_op"]["per_op"]["-"],
        mul_pct=100*f["one_op"]["per_op"]["*"],
        id_pct=100*f["id_acc"], best_id_pct=100*r["best_id_acc"],
        seen_pct=100*f["seen_acc"],
        ood_pct=None if f["ood_acc"] is None else 100*f["ood_acc"],
        id_ce=f["id_ce"], ood_ce=f["ood_ce"],
        train_pct=100*f["train_acc"], train_ce=f["train_ce"],
        amp_skips=f["amp_skips"], seconds=r["seconds"],
        trainable_params=r["trainable_params"],
        peak_vram_mib=r["peak_vram_mib"],
    )
    for n in sizes:
        a = f["eval"].get(str(n), f["eval"].get(n))
        row[f"ops_{n}_pct"] = None if a is None else 100*a["accuracy"]
        row[f"examples_{n}"] = f["train_examples"].get(
            str(n), f["train_examples"].get(n, 0)
        )
    return row


def collect_results(root, signature):
    rows = []
    for p in sorted(root.glob("P*C*N*I*E*_seed*/result.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["signature"] == signature and r["status"] == "completed":
                rows.append(r)
        except (OSError, ValueError, KeyError):
            print(f"Skipping unreadable result: {p}", flush=True)
    return rows


def write_analysis(root, cfg, signature):
    results = collect_results(root, signature)
    sizes = sorted(set(cfg.test_ops) | set(range(cfg.ops_min, cfg.ops_max+1)))
    if not results:
        return
    rows = [summary_row(r, sizes) for r in results]
    rows.sort(key=lambda q: (-q["one_op_pct"], -q["id_pct"], q["changes"], q["seed"]))
    atomic_csv(root/"summary.csv", rows, list(rows[0]))
    atomic_json(root/"summary.json", rows)
    effects = factor_effects(results)
    interactions = interaction_effects(results)
    atomic_csv(root/"effects.csv", effects, [
        "factor", "metric", "matched_pairs", "mean_pp", "median_pp",
        "min_pp", "max_pp", "improved", "tied", "worsened",
    ])
    atomic_csv(root/"interactions.csv", interactions, [
        "factor_a", "factor_b", "metric", "matched_quartets",
        "mean_interaction_pp", "min_pp", "max_pp",
    ])

    R = indexed_results(results)
    zero = (False,)*len(FACTOR_NAMES)
    full = (True,)*len(FACTOR_NAMES)
    lines = [
        f"BERT-ARITH ABLATION: completed {len(results)} runs",
        f"Budget: {cfg.steps:,} update attempts per configuration",
        "P = sinusoidal, C = curriculum, N = pre-LN, I = torch init, E = large eps.",
        "Every percentage-point effect is a matched contrast; positive = improvement.",
        "One-op table is an exhaustive competence test, not unique-expression holdout.",
        "Curriculum lengths may differ at 5000 steps. Compare per-length exposure as well.",
        "",
        "BASELINE AND SINGLE CHANGES:",
    ]
    for seed in sorted({r["seed"] for r in results}):
        a = R.get((seed, zero))
        if a is None:
            continue
        lines.append(f"seed {seed}:")
        lines.append(
            f"  baseline: one-op={pct(metric(a,'one_op'))}, "
            f"ID={pct(metric(a,'id'))}, first 300/300={a['first_perfect_step']}"
        )
        for i, factor in enumerate(FACTOR_NAMES):
            bits = tuple(j == i for j in range(len(FACTOR_NAMES)))
            b = R.get((seed, bits))
            if b is None:
                continue
            lines.append(
                f"  {factor:12s}: one-op={pct(metric(b,'one_op'))}, "
                f"ID={pct(metric(b,'id'))}, "
                f"one-op change={100*(metric(b,'one_op')-metric(a,'one_op')):+.2f} pp, "
                f"first 300/300={b['first_perfect_step']}, active={b['active_max']}"
            )
        b = R.get((seed, full))
        if b is not None:
            lines.append(
                f"  all changes: one-op={pct(metric(b,'one_op'))}, "
                f"ID={pct(metric(b,'id'))}, first 300/300={b['first_perfect_step']}, "
                f"active={b['active_max']}"
            )
            lines.append("  Removing one change from the all-on variant:")
            for i, factor in enumerate(FACTOR_NAMES):
                bits = tuple(j != i for j in range(len(FACTOR_NAMES)))
                c = R.get((seed, bits))
                if c is not None:
                    lines.append(
                        f"    without {factor:12s}: "
                        f"one-op={pct(metric(c,'one_op'))}, ID={pct(metric(c,'id'))}"
                    )
    lines += ["", "MEAN MATCHED EFFECTS ON FINAL ONE-OP AND FIXED ID ACCURACY:"]
    for metric_name in ("one_op", "id"):
        for e in sorted(
            (e for e in effects if e["metric"] == metric_name),
            key=lambda e: -e["mean_pp"],
        ):
            lines.append(
                f"  {metric_name:7s} {e['factor']:12s}: "
                f"{e['mean_pp']:+7.2f} pp, "
                f"pairs={e['matched_pairs']}, range=[{e['min_pp']:+.2f}, {e['max_pp']:+.2f}]"
            )
    lines += ["", "MINIMAL CHANGE SETS REACHING >=99% ON ONE-OP TABLE:"]
    successful = sorted((q for q in rows if q["one_op_pct"] >= 99.0),
                        key=lambda q:(q["changes"],-q["id_pct"],q["seed"]))
    if successful:
        for q in successful[:10]:
            on = ", ".join(k for k in FACTOR_NAMES if q[k]) or "(baseline)"
            lines.append(
                f"  {q['case']} seed={q['seed']}, {q['changes']} changes: {on}; "
                f"one-op={q['one_op_pct']:.2f}%, ID={q['id_pct']:.2f}%, active={q['active_max']}"
            )
    else:
        lines.append("  none yet")
    lines += ["", "A single seed and a 5000-step budget show finite-budget effects, not guaranteed convergence."]
    (root/"analysis.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Saved comparison: {len(rows)} completed runs -> {root/'summary.csv'}", flush=True)


def main(cfg=CONFIG):
    validate(cfg)
    signature = study_signature(cfg)
    root = Path(cfg.out) / f"steps_{cfg.steps}_{signature}"
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if cfg.device == "auto" else cfg.device
    )
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    rng = random.Random(cfg.validation_seed)
    sizes = sorted(set(cfg.test_ops) | set(range(cfg.ops_min, cfg.ops_max+1)))
    # Exactly the same holdout draw for every configuration.
    data = {n: tasks(cfg.n_test, n, rng, device) for n in sizes}
    table = one_op_table(device)
    plan = case_plan(cfg)
    atomic_json(root/"study.json", dict(
        config=asdict(cfg), signature=signature, factor_values=FACTOR_VALUES,
        cases=[dict(case=v.name, seed=s) for v,s in plan],
        controls="matched per-length example streams; final-answer loss",
    ))
    print(
        f"BERT-ARITH factorial experiment | {len(plan)} runs | "
        f"{cfg.steps:,} steps each | total {len(plan)*cfg.steps:,} | {device}\n"
        f"Output: {root}\n"
        "P=sinusoidal C=curriculum N=pre-LN I=torch-init E=large-eps",
        flush=True,
    )
    start = time.monotonic()
    completed_now = 0
    failures = []
    try:
        for i,(v,seed) in enumerate(plan,1):
            path=case_directory(root,v,seed)
            print(f"\n[{i}/{len(plan)}] {v.name} seed={seed}", flush=True)
            prev=path/"result.json"
            if cfg.skip_completed and prev.is_file():
                try:
                    r=json.loads(prev.read_text(encoding="utf-8"))
                except (ValueError,OSError):
                    r={}
                if r.get("status")=="completed" and r.get("signature")==signature and r.get("steps_done")==cfg.steps:
                    print("  already completed, skipped",flush=True)
                    continue
            if prev.is_file():
                # Preserve an old result when an explicit rerun is requested.
                prev.replace(path/f"result_{time.time_ns()}.json")
            try:
                r=run_case(cfg,v,seed,data,table,device,path,signature)
                completed_now+=1
                print(
                    f"  DONE: table {pct(r['final']['one_op']['accuracy'])}, "
                    f"fixed ID {pct(r['final']['id_acc'])}, OOD {pct(r['final']['ood_acc'])}, "
                    f"time {hms(r['seconds'])}", flush=True
                )
            except Exception as e:
                # A failed variant must not erase completed experiments.
                path.mkdir(parents=True,exist_ok=True)
                failure=dict(signature=signature,status="failed",variant=asdict(v),
                             seed=seed,error=str(e),traceback=traceback.format_exc())
                atomic_json(path/"failure.json",failure)
                failures.append((v.name,seed,str(e)))
                print(f"  FAILED: {e}",flush=True)
            finally:
                gc.collect()
                if device.type=="cuda":
                    torch.cuda.empty_cache()
            write_analysis(root,cfg,signature)
    except KeyboardInterrupt:
        print("\nInterrupted; completed cases are saved. Run again to continue.",flush=True)
    finally:
        write_analysis(root,cfg,signature)
    print(f"Finished in {hms(time.monotonic()-start)}; new completed {completed_now}; failed {len(failures)}.",flush=True)
    if failures:
        for f in failures:print("  failure:",*f,flush=True)
    print(f"Read: {root/'analysis.txt'} and {root/'summary.csv'}",flush=True)


if __name__ == "__main__":
    main()

```