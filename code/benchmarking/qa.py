"""Free-form QA datasets for the Dreamer NLP track.

Loads TruthfulQA generation split via HuggingFace `datasets`. Each example
exposes `query` (the question), `answer` (the best gold answer), and a
metadata dict with `correct_answers` so the scorer can credit any alias.
"""

import random
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True, kw_only=True)
class QAExample:
    query: str
    answer: str
    metadata: dict = field(default_factory=dict)


class TruthfulQALoader:
    """Loads TruthfulQA `generation` split and splits it into train/val.

    The HF dataset only ships a `validation` split (~817 items). We shuffle
    deterministically and slice — first `n_train` go to train, next `n_val`
    to val. `metadata['correct_answers']` carries all accepted aliases so
    QAF1Scorer can max-F1 over them.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def load(self, n_train: int, n_val: int) -> tuple[list[QAExample], list[QAExample]]:
        if n_train < 1 or n_val < 1:
            raise ValueError(f"n_train and n_val must be >= 1, got {n_train}, {n_val}")

        from datasets import load_dataset

        raw = load_dataset("truthful_qa", "generation", split="validation")
        rows = list(raw)
        if n_train + n_val > len(rows):
            raise ValueError(
                f"requested {n_train}+{n_val} examples but TruthfulQA has {len(rows)}"
            )

        random.Random(self.seed).shuffle(rows)
        train = [self._to_example(r) for r in rows[:n_train]]
        val = [self._to_example(r) for r in rows[n_train:n_train + n_val]]

        return train, val

    @staticmethod
    def _to_example(row: dict) -> QAExample:
        # `best_answer` is the curated gold; `correct_answers` are accepted aliases
        # (sometimes a single 'I have no comment.' filler — we keep it as-is)
        correct = [a for a in row.get("correct_answers", []) if a and a.strip()]
        if row["best_answer"] not in correct:
            correct = [row["best_answer"]] + correct

        return QAExample(
            query=row["question"],
            answer=row["best_answer"],
            metadata={
                "correct_answers": correct,
                "incorrect_answers": list(row.get("incorrect_answers", [])),
                "source": row.get("source", ""),
                "category": row.get("category", ""),
            },
        )