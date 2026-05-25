import math
from collections import Counter


def _repetition_ratio(text: str, n: int = 3) -> float:
    tokens = (text or "").split()
    if len(tokens) < n + 1:
        return 0.0

    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    unique = len(set(ngrams))

    return 1.0 - unique / len(ngrams)


def _cell_usage(traces, n_cells: int) -> dict:
    counts: Counter = Counter()
    for tr in traces:
        for st in tr.steps:
            counts[st.selected_cell_idx] += 1

    total = sum(counts.values())
    if total == 0:
        return {
            "cell_hist": [0] * n_cells,
            "cell_usage_entropy": 0.0,
            "cell_usage_max_p": 0.0,
        }

    hist = [counts.get(i, 0) for i in range(n_cells)]
    fracs = [c / total for c in hist]
    entropy = -sum(p * math.log(p) for p in fracs if p > 0)
    max_p = max(fracs)

    return {
        "cell_hist": hist,
        "cell_usage_entropy": entropy,
        "cell_usage_max_p": max_p,
    }


def compute_rollout_diagnostics(traces, n_cells: int) -> dict:
    if not traces:
        return {}

    out: dict = _cell_usage(traces, n_cells)

    step_lens = [len(st.result_text or "") for tr in traces for st in tr.steps]
    commit_lens = [len(tr.final_answer or "") for tr in traces]
    out["output_len_mean"] = sum(step_lens) / max(len(step_lens), 1)
    out["output_len_max"] = max(step_lens) if step_lens else 0
    out["commit_len_mean"] = sum(commit_lens) / max(len(commit_lens), 1)
    out["commit_len_max"] = max(commit_lens) if commit_lens else 0

    rep_rates = [_repetition_ratio(st.result_text or "") for tr in traces for st in tr.steps]
    out["repetition_rate_mean"] = sum(rep_rates) / max(len(rep_rates), 1)
    commit_reps = [_repetition_ratio(tr.final_answer or "") for tr in traces]
    out["commit_repetition_rate_mean"] = sum(commit_reps) / max(len(commit_reps), 1)

    scores = [tr.final_score for tr in traces if tr.final_score is not None]
    if scores:
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        out["rollout_score_median"] = sorted_scores[n // 2]
        out["rollout_score_p25"] = sorted_scores[n // 4]
        out["rollout_score_p75"] = sorted_scores[(3 * n) // 4]
        out["rollout_em_rate"] = sum(1 for s in scores if s == 1.0) / n

    return out


def compute_phi_stats(replay_buffer) -> dict:
    abs_max: list[float] = []
    stds: list[float] = []
    for tr in replay_buffer._buffer:
        if tr.phi is None or tr.phi.numel() == 0:
            continue

        abs_max.append(float(tr.phi.abs().max()))
        stds.append(float(tr.phi.std()) if tr.phi.numel() > 1 else 0.0)

    if not abs_max:
        return {}

    return {
        "phi_abs_max_mean": sum(abs_max) / len(abs_max),
        "phi_std_mean": sum(stds) / len(stds),
    }
