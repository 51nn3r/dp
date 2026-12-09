"""BERT arithmetic, signed binary output, 25000 steps, no modulo.
Python >=3.9, PyTorch >=2.3. Run: python bert_arith_binary.py
All settings in Config. Final-answer supervision only.
Binary sign-magnitude: output[0] = sign (1 is negative), output[1:] =
magnitude bits, least significant first. Decode hard bits for accuracy.
Loss modes: hybrid = bit BCE + numeric MSE; mse = numeric MSE only;
bce = bit BCE only. Numeric loss uses soft sigmoid bits, never round().
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    steps: int = 25_000
    seed: int = 0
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
    device: str = 'auto'
    amp: bool = True
    # Change to 'mse' for the requested pure decoded-number regression.
    # 'bce' is also available for a bitwise-only control experiment.
    loss_mode: str = 'hybrid'
    numeric_weight: float = 1.0
    # 'length': scale by the known upper bound 9**(n_ops+1).
    # 'fixed': scale by 10, exactly as in the scalar regression experiment.
    numeric_scale: str = 'length'
    target_scale: float = 10.0
    out: str = 'runs/bert_arith_binary' 


CONFIG = Config()
PLUS, LP, RP, CLS, VOCAB = 11, 14, 15, 16, 32
OP_NAMES = ('+', '-', '*')


def operation(op, a, b):
    if op == 0:
        return a + b
    if op == 1:
        return a - b
    return a * b


def gen_expr(n_ops, rng):
    if n_ops == 0:
        d = rng.randrange(10)
        return [d + 1], d
    k = rng.randrange(n_ops)
    lt, lv = gen_expr(k, rng)
    rt, rv = gen_expr(n_ops - 1 - k, rng)
    op = rng.randrange(3)
    return [LP] + lt + [PLUS + op] + rt + [RP], operation(op, lv, rv)


def tasks(batch, n_ops, rng, device='cpu'):
    xs, ys = zip(*(gen_expr(n_ops, rng) for _ in range(batch)))
    return (torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device))


def one_op_table(device='cpu'):
    xs, ys = [], []
    for op in range(3):
        for a in range(10):
            for b in range(10):
                xs.append([LP, a + 1, PLUS + op, b + 1, RP])
                ys.append(operation(op, a, b))
    return (torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device))


class TaskStreams:
    def __init__(self, cfg, seed, device):
        self.cfg, self.device = cfg, device
        self.length_rng = random.Random(seed)
        self.example_rngs = {
            n: random.Random(seed + 1_000_003 * (n + 1) + 137)
            for n in range(cfg.ops_min, cfg.ops_max + 1)
        }

    def next(self, active_max):
        n = self.length_rng.randint(self.cfg.ops_min, active_max)
        x, y = tasks(self.cfg.batch, n, self.example_rngs[n], self.device)
        return n, x, y


class BertArith(nn.Module):
    """P0/N0/I1/E1, with the original pooler and binary output."""
    def __init__(self, cfg, max_len):
        super().__init__()
        d = cfg.d
        self.token = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d)
        self.emb_norm = nn.LayerNorm(d, eps=1e-5)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.heads, dim_feedforward=4*d,
                dropout=cfg.dropout, activation='gelu', batch_first=True,
                norm_first=False, layer_norm_eps=1e-5)
            for _ in range(cfg.layers)
        ])
        self.pooler = nn.Linear(d, d)
        self.mag_bits = magnitude_bits(max(cfg.ops_max, *cfg.test_ops))
        self.out = nn.Linear(d, 1 + self.mag_bits)
        self.register_buffer('bit_weights', 2 ** torch.arange(self.mag_bits, dtype=torch.long))
        # I1: retain PyTorch default initialization throughout.

    def forward(self, x):
        cls = torch.full((x.size(0), 1), CLS, dtype=x.dtype, device=x.device)
        x = torch.cat((cls, x), dim=1)
        p = torch.arange(x.size(1), device=x.device)
        h = self.dropout(self.emb_norm(self.token(x) + self.pos(p)))
        for block in self.blocks:
            h = block(h)
        return self.out(self.dropout(torch.tanh(self.pooler(h[:, 0]))))


def max_magnitude(n_ops):
    # Every leaf is <= 9; for child bounds A,B >= 9, A+B <= A*B.
    # Thus +/-/* all preserve the bound 9**number_of_leaves.
    return 9 ** (n_ops + 1)


def magnitude_bits(n_ops):
    return max_magnitude(n_ops).bit_length()


def active_bits(x):
    # The generator always emits exactly 4*n_ops+1 tokens (before CLS).
    return magnitude_bits((x.size(1) - 1) // 4)


def encode_bits(y, weights):
    magnitude = y.abs().unsqueeze(-1)
    bits = ((magnitude.bitwise_and(weights)) != 0).float()
    return torch.cat(((y < 0).float().unsqueeze(-1), bits), dim=-1)


def hard_decode(logits, weights):
    bits = logits >= 0  # sigmoid(logit) >= 0.5
    magnitude = (bits[:, 1:].long() * weights).sum(-1)
    return torch.where(bits[:, 0], -magnitude, magnitude)


def binary_losses(logits, y, weights, n_ops, cfg):
    # FP32 outside AMP: powers and squared errors must not use FP16.
    logits = logits.float()
    targets = encode_bits(y, weights)
    bit_loss = F.binary_cross_entropy_with_logits(logits, targets)
    p = logits.sigmoid()
    # Differentiable sign-magnitude decode. Compute in scaled units
    # directly to avoid huge intermediate losses on long expressions.
    scale = float(max_magnitude(n_ops)) if cfg.numeric_scale == 'length' else cfg.target_scale
    value_scaled = (1 - 2*p[:, 0]) * (p[:, 1:] * (weights.float()/scale)).sum(-1)
    numeric_loss = F.mse_loss(value_scaled, y.float()/scale)
    if cfg.loss_mode == 'mse':
        loss = numeric_loss
    elif cfg.loss_mode == 'bce':
        loss = bit_loss
    else:
        loss = bit_loss + cfg.numeric_weight * numeric_loss
    return loss, bit_loss, numeric_loss


def fmt(x):
    return f'{100*x:6.2f}%'


def evaluate(model, x, y, cfg):
    """Full precision eval. Accuracy uses integer hard-decoded bits."""
    with torch.no_grad():
        was_training = model.training
        model.eval()
        try:
            k = active_bits(x)
            weights = model.bit_weights[:k]
            predictions, correct_bits = [], 0
            for i in range(0, len(y), cfg.eval_batch):
                logits = model(x[i:i+cfg.eval_batch])[:, :k+1]
                predictions.append(hard_decode(logits, weights))
                target = encode_bits(y[i:i+cfg.eval_batch], weights)
                correct_bits += ((logits >= 0) == target.bool()).sum().item()
            rounded = torch.cat(predictions)
            err = rounded.double() - y.double()
            ok = rounded == y
            return dict(accuracy=ok.double().mean().item(),
                        count=ok.sum().item(), n=len(y),
                        bit_accuracy=correct_bits / (len(y)*(k+1)),
                        mae=err.abs().mean().item(),
                        rmse=err.square().mean().sqrt().item(),
                        mse=err.square().mean().item(),
                        within_one=((rounded-y).abs() <= 1).double().mean().item(),
                        pred_min=rounded.min().item(), pred_max=rounded.max().item(),
                        target_min=y.min().item(), target_max=y.max().item())
        finally:
            model.train(was_training)


def average(ev, sizes, key):
    vals = [ev[n][key] for n in sizes if n in ev]
    return sum(vals)/len(vals) if vals else None


def main(cfg=CONFIG):
    assert cfg.steps > 0 and cfg.eval_every > 0 and cfg.batch > 0
    assert cfg.target_scale > 0 and 1 <= cfg.ops_min <= cfg.ops_max
    assert cfg.loss_mode in ('hybrid', 'mse', 'bce')
    assert cfg.numeric_scale in ('length', 'fixed') and cfg.numeric_weight >= 0
    assert magnitude_bits(max(cfg.ops_max, *cfg.test_ops)) <= 62, 'integer bit width exceeds safe int64 range' 
    assert cfg.eval_batch > 0 and cfg.n_test > 0 and cfg.promotion_patience > 0
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if cfg.device == 'auto' else cfg.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(cfg.seed)
    amp = device.type == 'cuda' and cfg.amp
    planned = tuple(range(cfg.ops_min, cfg.ops_max+1))
    sizes = sorted(set(planned) | set(cfg.test_ops))
    rng = random.Random(cfg.validation_seed)
    data = {n: tasks(cfg.n_test, n, rng, device) for n in sizes}
    table = one_op_table(device)
    max_len = max(cfg.max_len, 4*max(sizes)+2)
    model = BertArith(cfg, max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    streams = TaskStreams(cfg, cfg.seed, device)
    path = Path(cfg.out) / f'P0C1N0I1E1_{cfg.loss_mode}_{cfg.numeric_scale}_steps{cfg.steps}_seed{cfg.seed}_{time.time_ns()}'
    path.mkdir(parents=True, exist_ok=False)
    (path/'config.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    print(f'BERT-ARITH BINARY | P0C1N0I1E1 | {cfg.steps:,} steps | {device} | AMP={amp}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,} | batch={cfg.batch} | bits={model.mag_bits+1} | loss={cfg.loss_mode} | numeric_scale={cfg.numeric_scale}')
    print(f'Output: {path}\nExact accuracy: hard-decoded integer == target; MAE/RMSE in original units.', flush=True)
    print(f'val = exact accuracy (%) for ops {planned}; MAE/RMSE/bits = one-op table; MSEtr = hard-decoded train MSE; BCE/num/loss = train objectives. Bits beyond the expression-length bound are masked.', flush=True)
    active_max, streak, skips = cfg.ops_min, 0, 0
    stats = torch.zeros(9, device=device, dtype=torch.float64)
    batches, examples = 0, {n: 0 for n in planned}
    promotions, first_perfect, best_id = [], None, -1.0
    before = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    with (path/'history.jsonl').open('w', encoding='utf-8') as log, (path/'metrics.csv').open('w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['step','active_max','split','ops','accuracy','mae','rmse','mse','within_one','bit_accuracy','n'])
        writer.writeheader()
        for step in range(1, cfg.steps+1):
            lr = cfg.lr * min(1., step/max(1, cfg.warmup))
            for group in opt.param_groups:
                group['lr'] = lr
            n, x, y = streams.next(active_max)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                z = model(x)
            k = active_bits(x)
            z = z[:, :k+1]
            weights = model.bit_weights[:k]
            loss, bit_loss, numeric_loss = binary_losses(z, y, weights, n, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            old_scale = scaler.get_scale() if amp else 1.
            scaler.step(opt)
            scaler.update()
            if amp:
                skips += int(scaler.get_scale() < old_scale)
            with torch.no_grad():
                pred = hard_decode(z.detach(), weights)
                stats[0] += (pred.double()-y.double()).square().sum()
                stats[1] += (pred==y).sum()
                stats[2] += len(y)
                stats[3] += (grad.detach()>cfg.clip)
                stats[4] += loss.detach()*len(y)
                stats[5] += bit_loss.detach()*len(y)
                stats[6] += numeric_loss.detach()*len(y)
                stats[7] += ((z.detach()>=0)==encode_bits(y, weights).bool()).sum()
                stats[8] += y.numel()*(k+1)
            examples[n] += len(y)
            batches += 1
            if step % cfg.eval_every and step != cfg.steps:
                continue
            ev = {n: evaluate(model, *data[n], cfg) for n in (sizes if step==cfg.steps else planned)}
            probe = evaluate(model, *table, cfg)
            per_op = {op: evaluate(model, table[0][i*100:(i+1)*100], table[1][i*100:(i+1)*100], cfg)
                      for i,op in enumerate(OP_NAMES)}
            if probe['count']==300 and first_perfect is None:
                first_perfect = step
            seen = tuple(range(cfg.ops_min, active_max+1))
            id_acc = average(ev, planned, 'accuracy')
            ood_acc = average(ev, [n for n in sizes if n not in planned], 'accuracy')
            mastered = all(ev[k]['accuracy'] >= cfg.promotion_acc for k in seen)
            if cfg.require_exact_one_op and 1 in seen:
                mastered = mastered and probe['count']==300
            streak = streak+1 if mastered else 0
            promote = streak >= cfg.promotion_patience and active_max < cfg.ops_max and step < cfg.steps
            ss = stats.cpu().tolist()
            elapsed = time.monotonic()-before
            peak = torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None
            record = dict(step=step, active_max=active_max, lr=lr,
                          train_accuracy=ss[1]/ss[2], train_mse=ss[0]/ss[2],
                          train_scaled_mse=ss[0]/ss[2]/cfg.target_scale**2,
                          train_loss=ss[4]/ss[2], train_bit_bce=ss[5]/ss[2],
                          train_numeric_loss=ss[6]/ss[2], train_bit_accuracy=ss[7]/ss[8],
                          grad_norm=float(grad), clip_fraction=ss[3]/batches,
                          amp_skips=skips, peak_vram_mib=peak, id_acc=id_acc,
                          seen_acc=average(ev, seen, 'accuracy'), ood_acc=ood_acc,
                          one_op=probe, per_op=per_op, eval=ev, elapsed=elapsed,
                          train_examples=dict(examples), promote=promote)
            if not all(math.isfinite(v) for v in [record['train_mse'], record['train_loss'], record['train_bit_bce'], record['train_numeric_loss'], probe['mse']] + [m['mse'] for m in ev.values()]):
                raise RuntimeError(f'Non-finite regression loss at step {step}')
            log.write(json.dumps(record, allow_nan=False)+'\n'); log.flush()
            for split, ops, m in [('one_op','all',probe)] + [('one_op',op,m) for op,m in per_op.items()] + [('val',k,m) for k,m in ev.items()]:
                writer.writerow(dict(step=step,active_max=active_max,split=split,ops=ops,
                                     **{k:m[k] for k in ('accuracy','mae','rmse','mse','within_one','bit_accuracy','n')}))
            csvfile.flush()
            # One line per evaluation; full per-length metrics remain in JSONL/CSV.
            acc_text = ' '.join(f'{100*ev[k]["accuracy"]:5.1f}' for k in planned)
            op_text = ' '.join(f'{op}{100*m["accuracy"]:5.1f}' for op,m in per_op.items())
            vram_text = f'{peak:.0f}M' if peak is not None else '--'
            ood_text = f'{100*ood_acc:5.1f}%' if ood_acc is not None else '--'
            extra = (' | next=' + str(active_max+1)) if promote else ''
            print(
                f'[{step:5d}/{cfg.steps}] A={active_max} | '
                f'train={100*record["train_accuracy"]:5.1f}% ID={100*id_acc:5.1f}% '
                f'seen={100*record["seen_acc"]:5.1f}% | '
                f'table={probe["count"]:3d}/300 [{op_text}] | '
                f'val[{acc_text}] | MAE={probe["mae"]:7.3f} '
                f'RMSE={probe["rmse"]:7.3f} MSEtr={record["train_mse"]:9.3g} | '
                f'bits={100*probe["bit_accuracy"]:5.1f}% BCE={record["train_bit_bce"]:7.4f} '
                f'num={record["train_numeric_loss"]:8.3g} loss={record["train_loss"]:8.3g} | '
                f'g={float(grad):6.3g} clip={100*record["clip_fraction"]:5.1f}% '
                f'skip={skips:3d} VRAM={vram_text} | OOD={ood_text} | {elapsed:7.1f}s'
                + extra, flush=True)
            if id_acc > best_id:
                best_id = id_acc
                torch.save(dict(model=model.state_dict(),config=asdict(cfg),step=step,metric=best_id), path/'best.pt')
            if promote:
                active_max += 1; streak = 0
                promotions.append(dict(step=step,next_max=active_max))
            stats.zero_(); batches=0
    torch.save(dict(model=model.state_dict(),config=asdict(cfg),step=cfg.steps), path/'last.pt')
    result = dict(final=record, best_id=best_id, first_perfect_step=first_perfect, promotions=promotions)
    (path/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(f'DONE | first 300/300: {first_perfect} | promotions: {promotions} | {path}', flush=True)
    return result


if __name__ == '__main__':
    main()
