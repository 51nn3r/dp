"""Small BERT-style encoder trained from scratch on arithmetic mod 10.
Requires Python 3.9+ and PyTorch >= 2.3. No Hugging Face or dataset downloads.
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PLUS, LP, RP, CLS, VOCAB = 11, 14, 15, 16, 32


def gen_expr(n_ops, rng):
    # Same task generator as cell_dreamer.py, including subtraction.
    if n_ops == 0:
        d = rng.randrange(10)
        return [d + 1], d
    k = rng.randrange(n_ops)
    lt, lv = gen_expr(k, rng)
    rt, rv = gen_expr(n_ops - 1 - k, rng)
    op = rng.randrange(3)
    v = (lv + rv) % 10 if op == 0 else (lv - rv) % 10 if op == 1 else (lv * rv) % 10
    return [LP] + lt + [PLUS + op] + rt + [RP], v


def tasks(batch, n_ops, rng, device='cpu'):
    xs, ys = zip(*(gen_expr(n_ops, rng) for _ in range(batch)))
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


class BertArith(nn.Module):
    def __init__(self, d=128, heads=4, layers=6, max_len=128, dropout=0.1):
        super().__init__()
        self.token = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d)
        self.emb_norm = nn.LayerNorm(d, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        # Independent weights; BERT-style bidirectional attention, post-LN, GELU.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d, nhead=heads, dim_feedforward=4*d,
                dropout=dropout, activation='gelu', batch_first=True,
                norm_first=False, layer_norm_eps=1e-12,
            ) for _ in range(layers)
        ])
        self.pooler = nn.Linear(d, d)
        self.out = nn.Linear(d, 10)
        self.apply(self.init_weights)

        # Keep the original initialization and RNG consumption above.
        # Replace only the learned positional table by fixed sin/cos values.
        # For even d, amplitude sqrt(2)*0.02 gives RMS 0.02, matching
        # the original positional initialization (and token embeddings).
        with torch.no_grad():
            weight = self.pos.weight
            p = torch.arange(max_len, dtype=weight.dtype, device=weight.device).unsqueeze(1)
            omega = torch.exp(
                torch.arange(0, d, 2, dtype=weight.dtype, device=weight.device)
                * (-math.log(10000.0) / d)
            )
            phase = p * omega
            pe = torch.empty_like(weight)
            pe[:, 0::2] = phase.sin()
            pe[:, 1::2] = phase[:, :d // 2].cos()
            weight.copy_(pe * (math.sqrt(2.0) * 0.02))
        self.pos.weight.requires_grad_(False)

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            nn.init.normal_(m.in_proj_weight, mean=0.0, std=0.02)
            if m.in_proj_bias is not None:
                nn.init.zeros_(m.in_proj_bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        cls = torch.full((x.size(0), 1), CLS, dtype=x.dtype, device=x.device)
        x = torch.cat((cls, x), dim=1)
        pos = torch.arange(x.size(1), device=x.device)
        h = self.dropout(self.emb_norm(self.token(x) + self.pos(pos)))
        # No causal mask. Each batch has a single length, so no padding mask.
        for block in self.blocks:
            h = block(h)
        return self.out(self.dropout(torch.tanh(self.pooler(h[:, 0]))))


def summarize(conf, ce):
    # Rows: true class, columns: predicted class.
    n = int(conf.sum())
    true = conf.sum(1)
    pred = conf.sum(0)
    return dict(n=n, accuracy=float(conf.diag().sum())/n, ce=float(ce),
                majority=float(true.max())/n, distinct=int((pred > 0).sum()),
                true_hist=true.tolist(), pred_hist=pred.tolist(),
                per_class_acc=[float(conf[i, i])/int(true[i]) if true[i] else None for i in range(10)],
                confusion=conf.tolist())


@torch.no_grad()
def evaluate(model, tests, device, batch):
    model.eval()
    result = {}
    for n, (x, y) in tests.items():
        loss = torch.zeros((), device=device)
        conf = torch.zeros(100, dtype=torch.long, device=device)
        for i in range(0, len(y), batch):
            xb = x[i:i+batch].to(device)
            yb = y[i:i+batch].to(device)
            logits = model(xb)  # FP32 evaluation for a stable comparison.
            pred = logits.argmax(dim=-1)
            loss += F.cross_entropy(logits, yb, reduction='sum')
            conf += torch.bincount(yb*10 + pred, minlength=100)
        result[n] = summarize(conf.cpu().reshape(10, 10), loss.item()/len(y))
    model.train()
    return result


def avg(rows, key):
    return sum(r[key] for r in rows)/len(rows) if rows else None


def fmt(v, pct=False):
    if v is None:
        return '  --  '
    return f'{100*v:6.2f}%' if pct else f'{v:.4f}'


def duration(sec):
    return time.strftime('%H:%M:%S', time.gmtime(max(0, sec)))


def show(record):
    r = record
    print('\n' + '='*88)
    print(f"STEP {r['step']:,}/{r['updates']:,}  |  {r['examples']:,} examples  |  elapsed {duration(r['elapsed'])}  |  ETA {duration(r['eta'])}")
    print(f"LR {r['lr']:.2e}  |  {r['examples_per_sec']:.0f} examples/s (train)  |  grad norm {r['grad_norm']:.3f}  |  AMP skipped {r['amp_skipped']}")
    if r['vram_peak_reserved_mib'] is not None:
        print(f"VRAM peak allocated / reserved: {r['vram_peak_allocated_mib']:.0f} / {r['vram_peak_reserved_mib']:.0f} MiB")
    print(f"TRAIN   acc {fmt(r['train_acc'], True)}  CE {fmt(r['train_ce'])}  |  "
          f"ID val {fmt(r['id_acc'], True)}  OOD test {fmt(r['ood_acc'], True)}  best ID {fmt(r['best_id'], True)}")
    print('-'*88)
    print(f"{'ops':>3} {'split':>5} {'train acc':>10} {'val/test acc':>13} {'CE':>8} {'majority':>9} {'classes':>8}  accuracy")
    print('-'*88)
    for n, v in r['eval'].items():
        tr = r['train_by_ops'].get(n, {})
        bar = '#' * round(v['accuracy']*12) + '.' * (12-round(v['accuracy']*12))
        print(f"{n:>3} {v['split']:>5} {fmt(tr.get('accuracy'), True):>10} {fmt(v['accuracy'], True):>13} "
              f"{v['ce']:8.4f} {fmt(v['majority'], True):>9} {v['distinct']:>5}/10  {bar}")
    print('-'*88)
    print('digit               ' + ' '.join(f'{i:>6}' for i in range(10)))
    for split in ('ID', 'OOD'):
        rows = [v for v in r['eval'].values() if v['split'] == split]
        if rows:
            for k, label in [('true_hist','true'), ('pred_hist','pred')]:
                hist = [sum(v[k][i] for v in rows) for i in range(10)]
                tot = sum(hist)
                print(f'{split:>3} {label:<15}' + ' '.join(f'{100*c/tot:5.1f}%' for c in hist))
    print('='*88, flush=True)


def main(a):
    if not (0 <= a.ops_min <= a.ops_max and a.updates > 0 and a.every > 0 and a.batch > 0 and a.n_test > 0
            and a.layers > 0 and a.heads > 0 and a.d > 0 and a.eval_batch > 0 and a.warmup >= 0
            and a.lr > 0 and a.weight_decay >= 0 and 0 <= a.dropout < 1 and a.clip > 0):
        raise ValueError('Invalid training configuration')
    if not a.test_ops or min(a.test_ops) < 0 or a.d % a.heads:
        raise ValueError('Invalid test_ops or d must be divisible by heads')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    trng = random.Random(12345)
    # Fixed independent evaluation draw, same generator and seed as cell_checks.py.
    # At small sizes the train/validation sets may overlap; this is not a holdout of unique expressions.
    test_ops = sorted(set(a.test_ops) | set(range(a.ops_min, a.ops_max+1)))
    tests = {n: tasks(a.n_test, n, trng) for n in test_ops}
    max_len = max(128, 4 * max(a.ops_max, *test_ops) + 2)
    model = BertArith(a.d, a.heads, a.layers, max_len, a.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    amp = device.type == 'cuda' and not a.no_amp
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    n_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy() | dict(resolved_device=str(device), amp=amp, params=n_params,
                                   trainable_params=trainable_params, position='fixed_sinusoidal',
                                   position_rms=0.02, max_len=max_len, eval_ops=test_ops)
    (out/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print('='*88)
    print('BERT-ARITH  |  bidirectional encoder  |  mod 10  |  supervised classification')
    print(f'Device: {device} | AMP: {amp} | Parameters: {n_params:,} | Output: {out}')
    print(f'Position: fixed sinusoidal (RMS=0.02) | Trainable parameters: {trainable_params:,}')
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        print(f'GPU: {props.name} | VRAM: {props.total_memory/2**20:.0f} MiB')
        torch.cuda.reset_peak_memory_stats(device)
    print(f'Model: {a.layers} independent layers, d={a.d}, heads={a.heads}, FFN={4*a.d}, dropout={a.dropout}')
    print(f'Train: {a.ops_min}..{a.ops_max} ops | batch={a.batch} | {a.updates:,} updates | eval={a.n_test} per size')
    print(f'AdamW: lr={a.lr:g}, decay={a.weight_decay:g}, warmup={a.warmup}, schedule={a.schedule}, clip={a.clip:g}')
    print('='*88, flush=True)

    # Include step zero to make collapse and improvement visible.
    model.train()
    best = None
    start = time.monotonic()
    train_seconds = 0.0
    interval_start = time.monotonic()
    # Per-size accumulators: loss sum, correct count, examples. No .item() per batch.
    stats = torch.zeros((a.ops_max-a.ops_min+1, 3), device=device)
    grad_sum = torch.zeros((), device=device)
    skipped = 0
    last_scale = scaler.get_scale() if amp else 1.0
    log_fields = ['step','examples','split','ops','accuracy','ce','majority','distinct','train_acc','train_ce','train_n','lr','id_acc','ood_acc','examples_per_sec','grad_norm','vram_peak_allocated_mib','vram_peak_reserved_mib']
    def checkpoint(step, target, score):
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                        config=config, max_len=max_len, step=step, val_accuracy=score,
                        rng_state=rng.getstate(), torch_rng_state=torch.get_rng_state(),
                        cuda_rng_state=torch.cuda.get_rng_state_all() if device.type=='cuda' else None), out/target)

    with (out/'metrics.jsonl').open('w', encoding='utf-8') as jf, (out/'metrics.csv').open('w', newline='', encoding='utf-8') as cf:
        writer = csv.DictWriter(cf, fieldnames=log_fields)
        writer.writeheader()
        for step in range(a.updates+1):
            if step:
                warm = min(1.0, step/max(1,a.warmup))
                progress = max(0.0, (step-a.warmup)/max(1,a.updates-a.warmup))
                lr = a.lr * warm
                if a.schedule == 'cosine' and step > a.warmup:
                    lr *= 0.1 + 0.9*0.5*(1+math.cos(math.pi*progress))
                for group in opt.param_groups:
                    group['lr'] = lr
                n = rng.randint(a.ops_min, a.ops_max)
                x, y = tasks(a.batch, n, rng, device)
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
                    row = stats[n-a.ops_min]
                    row[0] += loss.detach()*len(y)
                    row[1] += (logits.detach().argmax(-1)==y).sum()
                    row[2] += len(y)
                    grad_sum += torch.nan_to_num(grad_norm.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                lr = 0.0
            if step and step % a.every != 0 and step != a.updates:
                continue
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            interval_time = time.monotonic()-interval_start if step else 0.0
            train_seconds += interval_time
            values = stats.cpu().tolist()
            by_ops = {n: dict(ce=v[0]/v[2], accuracy=v[1]/v[2], n=int(v[2]))
                      for n, v in zip(range(a.ops_min,a.ops_max+1),values) if v[2]}
            seen = sum(v[2] for v in values)
            result = evaluate(model, tests, device, a.eval_batch)
            for n, v in result.items():
                v['split'] = 'ID' if a.ops_min <= n <= a.ops_max else 'OOD'
            id_rows = [v for v in result.values() if v['split']=='ID']
            ood_rows = [v for v in result.values() if v['split']=='OOD']
            id_acc, ood_acc = avg(id_rows,'accuracy'), avg(ood_rows,'accuracy')
            improved = best is None or id_acc > best
            if improved:
                best = id_acc
                checkpoint(step, 'best.pt', best)
            elapsed = time.monotonic()-start
            record = dict(step=step, updates=a.updates, examples=step*a.batch, lr=lr,
                          elapsed=elapsed, eta=(elapsed/step*(a.updates-step) if step else 0),
                          train_seconds=train_seconds, examples_per_sec=seen/max(interval_time,1e-9),
                          train_acc=sum(v[1] for v in values)/seen if seen else None,
                          train_ce=sum(v[0] for v in values)/seen if seen else None,
                          grad_norm=grad_sum.item()/max(1,seen/a.batch), amp_skipped=skipped,
                          id_acc=id_acc, ood_acc=ood_acc, id_ce=avg(id_rows,'ce'), ood_ce=avg(ood_rows,'ce'),
                          best_id=best, train_by_ops=by_ops, eval=result,
                          vram_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                          vram_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None)
            show(record)
            jf.write(json.dumps(record)+'\n'); jf.flush()
            for n,v in result.items():
                tr=by_ops.get(n,{})
                writer.writerow(dict(step=step, examples=step*a.batch, split=v['split'], ops=n,
                                     accuracy=v['accuracy'], ce=v['ce'], majority=v['majority'], distinct=v['distinct'],
                                     train_acc=tr.get('accuracy'), train_ce=tr.get('ce'), train_n=tr.get('n'),
                                     **{k:record[k] for k in ('lr','id_acc','ood_acc','examples_per_sec','grad_norm','vram_peak_allocated_mib','vram_peak_reserved_mib')}))
            cf.flush()
            checkpoint(step, 'last.pt', id_acc)
            stats.zero_(); grad_sum.zero_(); skipped=0
            interval_start=time.monotonic()
    print(f'Finished. Best ID accuracy: {100*best:.2f}%. Logs and checkpoints: {out}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='auto')
    p.add_argument('--d', type=int, default=128)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=6)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--eval_batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--schedule', choices=['constant','cosine'], default='constant')
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--updates', type=int, default=50000)
    p.add_argument('--ops_min', type=int, default=1)
    p.add_argument('--ops_max', type=int, default=6)
    p.add_argument('--test_ops', type=lambda s: [int(x) for x in s.split(',')], default=list(range(1,11)))
    p.add_argument('--n_test', type=int, default=500)
    p.add_argument('--every', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--out', default='runs/bert_arith_sinusoidal', help='Output directory; logs are overwritten on a new run')
    main(p.parse_args())
