import dataclasses

import pytest
import torch
from torch import nn

from nn.core.capabilities import ModelCapabilities
from nn.core.errors import (
    GenerationError,
    IncompatiblePatchError,
    ModelLoadError,
    NNError,
    PatchError,
    TrainingError,
    UnsupportedCapabilityError,
)
from nn.interfaces.embedding_model import EmbeddingModel
from nn.interfaces.qa_model import QAModel
from nn.patching.lora_patcher import LoRAConfig, LoRALinear, LoRAPatcher
from nn.patching.patch_guard import PatchGuard
from nn.patching.xgb_lora_patcher import XGBLoRAConfig, XGBLoRALinear, XGBLoRAPatcher
from nn.providers.local.local_embedding_model import LocalEmbeddingModel
from nn.providers.local.local_model_loader import LocalModelBundle, LocalModelLoader
from nn.providers.local.local_qa_model import LocalQAModel
from nn.schemas.generation import (
    DifferentiableGenerationResult,
    GenerationRequest,
    GenerationResult,
)
from nn.schemas.training import TrainingPart, TrainingResult
from nn.sessions.patched_model_session import PatchedModelSession
from nn.training.commands import (
    _build_metrics,
    _load_dataset,
    _run_training,
    train_lora,
    train_supervised_text,
    train_xgb_lora,
)
from nn.training.trainers import LoRATrainer, SupervisedTextTrainer


class TestModelCapabilities:
    def test_defaults_all_false(self):
        c = ModelCapabilities()
        assert not c.can_embed
        assert not c.can_answer
        assert not c.can_generate
        assert not c.supports_logits
        assert not c.supports_topk
        assert not c.supports_hidden_states
        assert not c.supports_embedding_gradients
        assert not c.supports_training
        assert not c.supports_lora
        assert not c.supports_xgb_lora

    def test_custom_values(self):
        c = ModelCapabilities(can_embed=True, supports_lora=True)
        assert c.can_embed
        assert c.supports_lora
        assert not c.can_answer

    def test_is_frozen(self):
        c = ModelCapabilities()
        with pytest.raises(dataclasses.FrozenInstanceError):
            c.can_embed = True


class TestErrors:
    def test_hierarchy(self):
        assert issubclass(UnsupportedCapabilityError, NNError)
        assert issubclass(ModelLoadError, NNError)
        assert issubclass(GenerationError, NNError)
        assert issubclass(TrainingError, NNError)
        assert issubclass(PatchError, NNError)
        assert issubclass(IncompatiblePatchError, PatchError)
        assert issubclass(IncompatiblePatchError, NNError)

    def test_caught_at_base_level(self):
        with pytest.raises(NNError):
            raise IncompatiblePatchError("x")

        with pytest.raises(PatchError):
            raise IncompatiblePatchError("x")


class TestGenerationRequest:
    def test_required_and_defaults(self):
        r = GenerationRequest(prompt="q")
        assert r.prompt == "q"
        assert r.max_new_tokens == 64
        assert r.temperature == 1.0
        assert r.top_k is None
        assert r.return_logits is False
        assert r.return_topk is False
        assert r.metadata == {}

    def test_overrides(self):
        r = GenerationRequest(
            prompt="q",
            max_new_tokens=10,
            temperature=0.7,
            top_k=50,
            return_logits=True,
        )
        assert r.max_new_tokens == 10
        assert r.temperature == 0.7
        assert r.top_k == 50
        assert r.return_logits is True

    def test_is_frozen(self):
        r = GenerationRequest(prompt="q")
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.temperature = 0.5


class TestGenerationResult:
    def test_required_text_and_defaults(self):
        r = GenerationResult(text="")
        assert r.text == ""
        assert r.token_ids is None
        assert r.logits is None
        assert r.topk_ids is None
        assert r.topk_probs is None
        assert r.topk_logits is None
        assert r.metadata == {}

    def test_metadata_default_is_independent(self):
        a = GenerationResult(text="")
        b = GenerationResult(text="")
        assert a.metadata is not b.metadata


class TestTrainingPart:
    def test_str_values(self):
        assert TrainingPart.FULL_MODEL == "full_model"
        assert TrainingPart.ATTENTION == "attention"
        assert TrainingPart.MLP == "mlp"
        assert TrainingPart.HEAD == "head"
        assert TrainingPart.EMBEDDINGS == "embeddings"
        assert TrainingPart.LORA_ADAPTERS == "lora_adapters"
        assert TrainingPart.XGB_COMPONENT == "xgb_component"
        assert TrainingPart.CUSTOM == "custom"

    def test_is_str_subclass(self):
        assert isinstance(TrainingPart.MLP, str)


class TestTrainingResult:
    def test_defaults(self):
        r = TrainingResult()
        assert r.model_id is None
        assert r.metrics == {}
        assert r.artifacts == []
        assert r.logs_path is None
        assert r.metadata == {}

    def test_collections_are_independent(self):
        a = TrainingResult()
        b = TrainingResult()
        assert a.metrics is not b.metrics
        assert a.artifacts is not b.artifacts


class TestLocalModelLoader:
    def test_loader_has_load_methods(self):
        loader = LocalModelLoader()
        assert hasattr(loader, "load_causal_lm")
        assert hasattr(loader, "load_embedding_model")

    def test_local_model_bundle_construct(self):
        m = LocalModelBundle(
            model="mod",
            tokenizer="tok",
            device=torch.device("cpu"),
            model_name_or_path="some/path",
        )
        assert m.model == "mod"
        assert m.tokenizer == "tok"
        assert m.device == torch.device("cpu")
        assert m.model_name_or_path == "some/path"
        assert m.metadata == {}

    def test_local_model_bundle_is_frozen(self):
        m = LocalModelBundle(
            model=None,
            tokenizer=None,
            device=torch.device("cpu"),
            model_name_or_path="x",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            m.model = "new"

    def test_resolve_device_explicit(self):
        loader = LocalModelLoader()
        assert loader._resolve_device("cpu") == torch.device("cpu")
        assert loader._resolve_device(torch.device("cpu")) == torch.device("cpu")

    def test_resolve_dtype_explicit(self):
        loader = LocalModelLoader()
        cpu = torch.device("cpu")
        assert loader._resolve_dtype("float32", cpu) == torch.float32
        assert loader._resolve_dtype("bfloat16", cpu) == torch.bfloat16
        assert loader._resolve_dtype(torch.float16, cpu) == torch.float16

    def test_resolve_dtype_unsupported(self):
        loader = LocalModelLoader()
        with pytest.raises(ValueError):
            loader._resolve_dtype("int8", torch.device("cpu"))


def _dummy_bundle():
    return LocalModelBundle(
        model=None,
        tokenizer=None,
        device=torch.device("cpu"),
        model_name_or_path="dummy",
    )


class TestLocalEmbeddingModel:
    def test_has_embed(self):
        m = LocalEmbeddingModel(_dummy_bundle())
        assert hasattr(m, "embed")

    def test_inherits_embedding_model(self):
        assert EmbeddingModel in LocalEmbeddingModel.__mro__

    def test_rejects_unknown_pooling(self):
        with pytest.raises(ValueError):
            LocalEmbeddingModel(_dummy_bundle(), pooling="weighted")

    def test_rejects_invalid_max_length(self):
        with pytest.raises(ValueError):
            LocalEmbeddingModel(_dummy_bundle(), max_length=0)

    def test_embed_rejects_empty_list(self):
        m = LocalEmbeddingModel(_dummy_bundle())
        with pytest.raises(ValueError):
            m.embed([])


class TestLocalQAModel:
    def test_has_answer(self):
        m = LocalQAModel(_dummy_bundle())
        assert hasattr(m, "answer")

    def test_has_generate(self):
        m = LocalQAModel(_dummy_bundle())
        assert hasattr(m, "generate")

    def test_inherits_qa_model(self):
        assert QAModel in LocalQAModel.__mro__

    def test_rejects_invalid_max_new_tokens(self):
        with pytest.raises(ValueError):
            LocalQAModel(_dummy_bundle(), default_max_new_tokens=0)

    def test_rejects_negative_temperature(self):
        with pytest.raises(ValueError):
            LocalQAModel(_dummy_bundle(), default_temperature=-0.1)

    def test_generate_rejects_invalid_max_new_tokens(self):
        m = LocalQAModel(_dummy_bundle())
        with pytest.raises(ValueError):
            m.generate(GenerationRequest(prompt="q", max_new_tokens=0))

    def test_generate_rejects_invalid_top_k(self):
        m = LocalQAModel(_dummy_bundle())
        with pytest.raises(ValueError):
            m.generate(GenerationRequest(prompt="q", top_k=0, return_topk=True))

    def test_forward_topk_rejects_empty_prompt(self):
        m = LocalQAModel(_dummy_bundle())
        with pytest.raises(ValueError):
            m.forward_topk_embeddings(prompt="", target_text="x")

    def test_forward_topk_rejects_empty_target(self):
        m = LocalQAModel(_dummy_bundle())
        with pytest.raises(ValueError):
            m.forward_topk_embeddings(prompt="q", target_text="")

    def test_forward_topk_rejects_invalid_k(self):
        m = LocalQAModel(_dummy_bundle())
        with pytest.raises(ValueError):
            m.forward_topk_embeddings(prompt="q", target_text="t", top_k=0)


class TestDifferentiableGenerationResult:
    def test_construct_with_required_fields(self):
        t = torch.zeros(1)
        r = DifferentiableGenerationResult(
            target_token_ids=t,
            logits=t,
            topk_ids=t,
            topk_logits=t,
            topk_probs=t,
            soft_embeddings=t,
        )
        assert r.ce_loss is None
        assert r.metadata == {}


class TestPatchGuard:
    def _model(self):
        return torch.nn.Linear(2, 2)

    def test_acquire_marks_patched(self):
        g = PatchGuard()
        m = self._model()
        assert not g.is_patched(m)
        g.acquire(m, "lora")
        assert g.is_patched(m)

    def test_release_unmarks(self):
        g = PatchGuard()
        m = self._model()
        g.acquire(m, "lora")
        g.release(m, "lora")
        assert not g.is_patched(m)

    def test_double_acquire_raises(self):
        g = PatchGuard()
        m = self._model()
        g.acquire(m, "lora")
        with pytest.raises(RuntimeError):
            g.acquire(m, "xgb_lora")

    def test_release_without_acquire_raises(self):
        g = PatchGuard()
        m = self._model()
        with pytest.raises(RuntimeError):
            g.release(m, "lora")

    def test_release_with_wrong_name_raises(self):
        g = PatchGuard()
        m = self._model()
        g.acquire(m, "lora")
        with pytest.raises(RuntimeError):
            g.release(m, "xgb_lora")

    def test_independent_models(self):
        g = PatchGuard()
        m1 = self._model()
        m2 = self._model()
        g.acquire(m1, "lora")
        assert g.is_patched(m1)
        assert not g.is_patched(m2)


class TestLoRAConfig:
    def test_defaults(self):
        c = LoRAConfig(rank=4)
        assert c.rank == 4
        assert c.alpha == 1.0
        assert c.dropout == 0.0
        assert c.target_modules == ("q_proj", "v_proj")
        assert c.train_base is False

    def test_rejects_invalid_rank(self):
        with pytest.raises(ValueError):
            LoRAConfig(rank=0)

    def test_rejects_invalid_alpha(self):
        with pytest.raises(ValueError):
            LoRAConfig(rank=4, alpha=0.0)

    def test_rejects_invalid_dropout(self):
        with pytest.raises(ValueError):
            LoRAConfig(rank=4, dropout=1.0)


class TestLoRALinear:
    def test_forward_matches_base_at_init(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(4, 6)
        lora = LoRALinear(base, LoRAConfig(rank=2))
        x = torch.randn(3, 4)
        # B is zero-initialized => LoRA contribution is zero at init.
        assert torch.allclose(lora(x), base(x))

    def test_forward_diverges_after_perturbing_b(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(4, 6)
        lora = LoRALinear(base, LoRAConfig(rank=2))
        torch.nn.init.normal_(lora.lora_b.weight)
        x = torch.randn(3, 4)
        assert not torch.allclose(lora(x), base(x))

    def test_output_shape(self):
        base = torch.nn.Linear(4, 6)
        lora = LoRALinear(base, LoRAConfig(rank=2))
        assert lora(torch.randn(3, 4)).shape == (3, 6)


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 6)
        self.k_proj = torch.nn.Linear(4, 6)
        self.v_proj = torch.nn.Linear(4, 6)


class TestLoRAPatcher:
    def test_apply_replaces_target_modules(self):
        m = _TinyModel()
        LoRAPatcher().apply(m, LoRAConfig(rank=2))
        assert isinstance(m.q_proj, LoRALinear)
        assert isinstance(m.v_proj, LoRALinear)
        assert isinstance(m.k_proj, torch.nn.Linear)
        assert not isinstance(m.k_proj, LoRALinear)

    def test_apply_freezes_base_when_train_base_false(self):
        m = _TinyModel()
        LoRAPatcher().apply(m, LoRAConfig(rank=2))
        trainable_names = {n for n, p in m.named_parameters() if p.requires_grad}
        for name in trainable_names:
            assert "lora_a" in name or "lora_b" in name

    def test_apply_keeps_base_trainable_when_train_base_true(self):
        m = _TinyModel()
        LoRAPatcher().apply(m, LoRAConfig(rank=2, train_base=True))
        for param in m.parameters():
            assert param.requires_grad

    def test_remove_restores_originals(self):
        m = _TinyModel()
        original_q = m.q_proj
        original_v = m.v_proj
        patcher = LoRAPatcher()
        patcher.apply(m, LoRAConfig(rank=2))
        patcher.remove(m)
        assert m.q_proj is original_q
        assert m.v_proj is original_v

    def test_remove_restores_requires_grad(self):
        m = _TinyModel()
        for p in m.parameters():
            p.requires_grad = True
        patcher = LoRAPatcher()
        patcher.apply(m, LoRAConfig(rank=2))
        patcher.remove(m)
        for p in m.parameters():
            assert p.requires_grad

    def test_double_apply_raises(self):
        m = _TinyModel()
        patcher = LoRAPatcher()
        patcher.apply(m, LoRAConfig(rank=2))
        with pytest.raises(RuntimeError):
            patcher.apply(m, LoRAConfig(rank=2))

    def test_remove_without_apply_raises(self):
        m = _TinyModel()
        with pytest.raises(RuntimeError):
            LoRAPatcher().remove(m)

    def test_trainable_parameters_lists_lora_only(self):
        m = _TinyModel()
        patcher = LoRAPatcher()
        patcher.apply(m, LoRAConfig(rank=2))
        params = patcher.trainable_parameters(m)
        all_lora = {id(m.q_proj.lora_a.weight), id(m.q_proj.lora_b.weight),
                    id(m.v_proj.lora_a.weight), id(m.v_proj.lora_b.weight)}
        assert {id(p) for p in params} == all_lora


class TestXGBLoRAConfig:
    def test_defaults(self):
        c = XGBLoRAConfig(rank=4)
        assert c.rank == 4
        assert c.alpha == 1.0
        assert c.dropout == 0.0
        assert c.target_modules == ("q_proj", "v_proj")
        assert c.train_base is False
        assert c.gate_scale == 1.0

    def test_rejects_invalid_gate_scale(self):
        with pytest.raises(ValueError):
            XGBLoRAConfig(rank=4, gate_scale=0.0)


class TestXGBLoRALinear:
    def test_forward_matches_base_at_init(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(4, 6)
        layer = XGBLoRALinear(base, XGBLoRAConfig(rank=2))
        x = torch.randn(3, 4)
        assert torch.allclose(layer(x), base(x))

    def test_set_gate_zero_disables_lora(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(4, 6)
        layer = XGBLoRALinear(base, XGBLoRAConfig(rank=2))
        torch.nn.init.normal_(layer.lora_b.weight)
        layer.set_gate(0.0)
        x = torch.randn(3, 4)
        assert torch.allclose(layer(x), base(x))

    def test_set_gate_tensor(self):
        torch.manual_seed(0)
        base = torch.nn.Linear(4, 6)
        layer = XGBLoRALinear(base, XGBLoRAConfig(rank=2))
        torch.nn.init.normal_(layer.lora_b.weight)
        x = torch.randn(3, 4)
        layer.set_gate(torch.zeros(3, 1))
        assert torch.allclose(layer(x), base(x))


class TestXGBLoRAPatcher:
    def test_apply_replaces_target_modules(self):
        m = _TinyModel()
        XGBLoRAPatcher().apply(m, XGBLoRAConfig(rank=2))
        assert isinstance(m.q_proj, XGBLoRALinear)
        assert isinstance(m.v_proj, XGBLoRALinear)
        assert not isinstance(m.k_proj, XGBLoRALinear)

    def test_remove_restores_originals(self):
        m = _TinyModel()
        original_q = m.q_proj
        patcher = XGBLoRAPatcher()
        patcher.apply(m, XGBLoRAConfig(rank=2))
        patcher.remove(m)
        assert m.q_proj is original_q

    def test_double_apply_raises(self):
        m = _TinyModel()
        patcher = XGBLoRAPatcher()
        patcher.apply(m, XGBLoRAConfig(rank=2))
        with pytest.raises(RuntimeError):
            patcher.apply(m, XGBLoRAConfig(rank=2))

    def test_set_gate_propagates_to_all_modules(self):
        m = _TinyModel()
        patcher = XGBLoRAPatcher()
        patcher.apply(m, XGBLoRAConfig(rank=2))
        patcher.set_gate(m, 0.5)
        assert m.q_proj.gate == 0.5
        assert m.v_proj.gate == 0.5

    def test_set_gate_without_patch_raises(self):
        m = _TinyModel()
        with pytest.raises(RuntimeError):
            XGBLoRAPatcher().set_gate(m, 1.0)

    def test_trainable_parameters_lists_lora_only(self):
        m = _TinyModel()
        patcher = XGBLoRAPatcher()
        patcher.apply(m, XGBLoRAConfig(rank=2))
        params = patcher.trainable_parameters(m)
        expected = {
            id(m.q_proj.lora_a.weight), id(m.q_proj.lora_b.weight),
            id(m.v_proj.lora_a.weight), id(m.v_proj.lora_b.weight),
        }
        assert {id(p) for p in params} == expected


class _RecordingPatcher:
    def __init__(self):
        self.apply_calls: list[tuple] = []
        self.remove_calls: list[object] = []

    def apply(self, model, config) -> None:
        self.apply_calls.append((model, config))

    def remove(self, model) -> None:
        self.remove_calls.append(model)


class _ExplodingPatcher(_RecordingPatcher):
    def remove(self, model) -> None:
        super().remove(model)
        raise RuntimeError("boom")


class TestPatchedModelSession:
    def test_apply_and_remove_on_context(self):
        patcher = _RecordingPatcher()
        session = PatchedModelSession(model="m", patcher=patcher, patch_config={"r": 4})

        with session as s:
            assert s is session
            assert patcher.apply_calls == [("m", {"r": 4})]
            assert patcher.remove_calls == []

        assert patcher.remove_calls == ["m"]

    def test_double_enter_raises(self):
        patcher = _RecordingPatcher()
        session = PatchedModelSession(model="m", patcher=patcher, patch_config=None)

        with session:
            with pytest.raises(RuntimeError):
                session.__enter__()

    def test_remove_runs_even_on_exception_inside_block(self):
        patcher = _RecordingPatcher()
        session = PatchedModelSession(model="m", patcher=patcher, patch_config=None)

        with pytest.raises(ValueError):
            with session:
                raise ValueError("inside")

        assert patcher.remove_calls == ["m"]

    def test_exit_without_enter_is_noop(self):
        patcher = _RecordingPatcher()
        session = PatchedModelSession(model="m", patcher=patcher, patch_config=None)
        session.__exit__(None, None, None)
        assert patcher.remove_calls == []


class TestLoadDataset:
    def test_parses_jsonl(self, tmp_path):
        path = tmp_path / "data.jsonl"
        path.write_text(
            '{"prompt": "p1", "target": "t1"}\n'
            '\n'
            '{"prompt": "p2", "target": "t2"}\n'
        )
        examples = _load_dataset(str(path))
        assert examples == [("p1", "t1"), ("p2", "t2")]

    def test_rejects_empty_file(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("")
        with pytest.raises(ValueError):
            _load_dataset(str(path))

    def test_rejects_missing_keys(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"prompt": "p1"}\n')
        with pytest.raises(ValueError):
            _load_dataset(str(path))


class _FakeTrainer:
    def __init__(self):
        self.calls: list[tuple] = []

    def train_step(self, prompts, targets, max_length):
        self.calls.append((tuple(prompts), tuple(targets), max_length))
        return {"loss": 0.5}


class TestRunTraining:
    def test_iterates_epochs_and_batches(self):
        trainer = _FakeTrainer()
        examples = [("p1", "t1"), ("p2", "t2"), ("p3", "t3")]
        cfg = {"training": {"epochs": 2, "batch_size": 2, "max_length": 8}}
        losses = _run_training(trainer, examples, cfg)
        assert len(losses) == 4  # 2 epochs * 2 batches per epoch
        assert trainer.calls[0] == (("p1", "p2"), ("t1", "t2"), 8)
        assert trainer.calls[1] == (("p3",), ("t3",), 8)

    def test_rejects_invalid_epochs(self):
        with pytest.raises(ValueError):
            _run_training(_FakeTrainer(), [("p", "t")], {"training": {"epochs": 0}})

    def test_rejects_invalid_batch_size(self):
        with pytest.raises(ValueError):
            _run_training(_FakeTrainer(), [("p", "t")], {"training": {"batch_size": 0}})


class TestBuildMetrics:
    def test_with_losses(self):
        m = _build_metrics([0.5, 0.4, 0.3], checkpoint="/tmp/x")
        assert m == {
            "n_steps": 3,
            "losses": [0.5, 0.4, 0.3],
            "final_loss": 0.3,
            "checkpoint": "/tmp/x",
        }

    def test_with_no_losses(self):
        m = _build_metrics([], checkpoint=None)
        assert m["n_steps"] == 0
        assert m["final_loss"] is None
        assert m["checkpoint"] is None


class TestCommandsExposeFunctions:
    def test_functions_callable(self):
        assert callable(train_supervised_text)
        assert callable(train_lora)
        assert callable(train_xgb_lora)


class _StubTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 0
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self._vocab = {}

    def __call__(self, text: str, add_special_tokens: bool = True):
        # Tokenize on whitespace; assign incremental ids starting from 1.
        ids = []
        for word in text.split():
            if word not in self._vocab:
                self._vocab[word] = len(self._vocab) + 1
            ids.append(self._vocab[word])
        return {"input_ids": ids}


class _FakeLMOutput:
    def __init__(self, loss):
        self.loss = loss


class _StubLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0]))

    def forward(self, input_ids, attention_mask, labels):
        valid = (labels != -100).to(self.w.dtype)
        denom = valid.sum().clamp_min(1.0)
        loss = (self.w * valid).sum() / denom
        return _FakeLMOutput(loss=loss)


class TestSupervisedTextTrainer:
    def test_rejects_empty_prompts(self):
        trainer = SupervisedTextTrainer(_StubLM(), _StubTokenizer(),
                                        torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1))
        with pytest.raises(ValueError):
            trainer.train_step([], [])

    def test_rejects_length_mismatch(self):
        m = _StubLM()
        trainer = SupervisedTextTrainer(m, _StubTokenizer(), torch.optim.SGD(m.parameters(), lr=0.1))
        with pytest.raises(ValueError):
            trainer.train_step(["a"], ["b", "c"])

    def test_rejects_invalid_max_length(self):
        m = _StubLM()
        trainer = SupervisedTextTrainer(m, _StubTokenizer(), torch.optim.SGD(m.parameters(), lr=0.1))
        with pytest.raises(ValueError):
            trainer.train_step(["a"], ["b"], max_length=0)

    def test_rejects_when_target_truncated_away(self):
        m = _StubLM()
        trainer = SupervisedTextTrainer(m, _StubTokenizer(), torch.optim.SGD(m.parameters(), lr=0.1))
        with pytest.raises(ValueError):
            trainer.train_step(["one two three"], ["four"], max_length=3)

    def test_step_runs_and_returns_loss(self):
        m = _StubLM()
        trainer = SupervisedTextTrainer(m, _StubTokenizer(), torch.optim.SGD(m.parameters(), lr=0.1))
        metrics = trainer.train_step(["q1"], [" a1"])
        assert "loss" in metrics
        assert isinstance(metrics["loss"], float)


class TestLoRATrainer:
    def test_delegates_train_step(self):
        m = _StubLM()
        patcher = LoRAPatcher()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        trainer = LoRATrainer(m, _StubTokenizer(), patcher, opt)
        metrics = trainer.train_step(["q1"], [" a1"])
        assert "loss" in metrics

    def test_optimizer_property(self):
        m = _StubLM()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        trainer = LoRATrainer(m, _StubTokenizer(), LoRAPatcher(), opt)
        assert trainer.optimizer is opt