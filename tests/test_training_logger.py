import json
import time

import pytest
import torch
from torch import nn

from evaluation.training_logger import (
    Stopwatch,
    TrainingLogger,
    flatten_metrics,
    gpu_memory_mb,
    lora_grad_norm,
)


class TestTrainingLoggerJsonl:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "log.jsonl"
        with TrainingLogger(path, format="jsonl") as log:
            log.log({"step": 0, "loss": 1.5})
            log.log({"step": 1, "loss": 1.2})

        lines = path.read_text().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0]) == {"step": 0, "loss": 1.5}
        assert json.loads(lines[1]) == {"step": 1, "loss": 1.2}

    def test_records_property(self, tmp_path):
        with TrainingLogger(tmp_path / "log.jsonl") as log:
            log.log({"a": 1})
            log.log({"a": 2})
            assert log.records == [{"a": 1}, {"a": 2}]


class TestTrainingLoggerCsv:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "log.csv"
        with TrainingLogger(path, format="csv") as log:
            log.log({"step": 0, "loss": 1.5})
            log.log({"step": 1, "loss": 1.2})

        lines = path.read_text().splitlines()
        assert lines[0] == "step,loss"
        assert lines[1] == "0,1.5"
        assert lines[2] == "1,1.2"

    def test_handles_missing_fields(self, tmp_path):
        path = tmp_path / "log.csv"
        with TrainingLogger(path, format="csv") as log:
            log.log({"step": 0, "loss": 1.5})
            log.log({"step": 1})  # missing 'loss'

        lines = path.read_text().splitlines()
        assert lines[2] == "1,"


class TestLoggerErrors:
    def test_rejects_unknown_format(self, tmp_path):
        with pytest.raises(ValueError):
            TrainingLogger(tmp_path / "x.txt", format="xml")

    def test_log_without_enter_raises(self, tmp_path):
        logger = TrainingLogger(tmp_path / "log.jsonl")
        with pytest.raises(RuntimeError):
            logger.log({"x": 1})


class TestFlattenMetrics:
    def test_flat_dict(self):
        assert flatten_metrics({"a": 1, "b": 2}) == {"a": 1, "b": 2}

    def test_nested_dict(self):
        flat = flatten_metrics({"world_model": {"total_loss": 1.0, "z_loss": 0.5}, "step": 7})
        assert flat == {"world_model.total_loss": 1.0, "world_model.z_loss": 0.5, "step": 7}

    def test_deep_nesting(self):
        flat = flatten_metrics({"a": {"b": {"c": 42}}})
        assert flat == {"a.b.c": 42}

    def test_custom_separator(self):
        flat = flatten_metrics({"a": {"b": 1}}, sep="/")
        assert flat == {"a/b": 1}


class _TinyModelWithLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_lora_a = nn.Linear(4, 2, bias=False)
        self.layer_lora_b = nn.Linear(2, 4, bias=False)
        self.unrelated = nn.Linear(4, 4)


class TestLoraGradNorm:
    def test_zero_when_no_grad(self):
        assert lora_grad_norm(_TinyModelWithLoRA()) == 0.0

    def test_only_counts_lora_params(self):
        m = _TinyModelWithLoRA()
        x = torch.randn(3, 4)
        loss = m.layer_lora_b(m.layer_lora_a(x)).sum() + m.unrelated(x).sum()
        loss.backward()

        unrelated_norm = m.unrelated.weight.grad.norm(2).item()
        norm = lora_grad_norm(m)
        assert norm > 0
        assert norm != unrelated_norm


class TestGpuMemory:
    def test_returns_none_on_cpu(self):
        # Hard to test cuda branch without GPU; ensure cpu-only returns None.
        if not torch.cuda.is_available():
            assert gpu_memory_mb() is None
        else:
            assert isinstance(gpu_memory_mb(), float)


class TestStopwatch:
    def test_measures_elapsed(self):
        with Stopwatch() as sw:
            time.sleep(0.01)
        assert sw.elapsed is not None
        assert sw.elapsed >= 0.005