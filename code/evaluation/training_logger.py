import csv
import json
import time
from pathlib import Path
from typing import IO

import torch
from torch import nn


class TrainingLogger:
    def __init__(self, path: str | Path, format: str = "jsonl"):
        if format not in ("jsonl", "csv"):
            raise ValueError(f"format must be 'jsonl' or 'csv', got {format!r}")

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.format = format
        self._file: IO | None = None
        self._csv_writer: csv.DictWriter | None = None
        self._fieldnames: list[str] | None = None
        self._records: list[dict] = []

    def __enter__(self) -> "TrainingLogger":
        self._file = self.path.open("w", newline="")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def log(self, record: dict) -> None:
        if self._file is None:
            raise RuntimeError("logger not opened; use as context manager")

        self._records.append(record)
        if self.format == "jsonl":
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()
            return

        if self._csv_writer is None:
            self._fieldnames = list(record.keys())
            self._csv_writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            self._csv_writer.writeheader()

        row = {k: record.get(k) for k in self._fieldnames}
        self._csv_writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def records(self) -> list[dict]:
        return list(self._records)


def flatten_metrics(metrics: dict, prefix: str = "", sep: str = ".") -> dict:
    flat: dict = {}
    for k, v in metrics.items():
        key = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(flatten_metrics(v, key, sep))
        else:
            flat[key] = v

    return flat


def lora_grad_norm(model: nn.Module) -> float:
    total_sq = 0.0
    for name, param in model.named_parameters():
        if ("lora_a" in name or "lora_b" in name) and param.grad is not None:
            total_sq += float(param.grad.detach().norm(2).item()) ** 2

    return total_sq ** 0.5


def gpu_memory_mb() -> float | None:
    if not torch.cuda.is_available():
        return None

    return torch.cuda.memory_allocated() / (1024 * 1024)


class Stopwatch:
    def __init__(self):
        self.start: float | None = None
        self.elapsed: float | None = None

    def __enter__(self) -> "Stopwatch":
        self.start = time.perf_counter()
        self.elapsed = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.start is not None:
            self.elapsed = time.perf_counter() - self.start