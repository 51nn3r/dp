import pytest
import torch

from dreamer.llm_actor import (
    LLMTopKLatentOutput,
    LLMTopKPlanGenerator,
    LLMTopKResultGenerator,
)
from dreamer.llm_latent import SoftTokenLatentProjector
from nn.providers.local.local_model_loader import LocalModelLoader
from nn.providers.local.local_qa_model import LocalQAModel


TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TOP_K = 4
LATENT_DEPTH = 16


def _load_qa():
    try:
        bundle = LocalModelLoader().load_causal_lm(
            TINY_LLAMA, device="cpu", dtype="float32",
        )
    except Exception as exc:
        pytest.skip(f"tiny Llama unavailable: {exc}")
    return bundle, LocalQAModel(bundle)


def _projector(input_dim: int, output_steps: int) -> SoftTokenLatentProjector:
    return SoftTokenLatentProjector(
        input_dim=input_dim,
        depth=LATENT_DEPTH,
        output_steps=output_steps,
    )


class TestLLMTopKPlanGenerator:
    def test_forward_returns_expected_shapes(self):
        bundle, qa = _load_qa()
        gen = LLMTopKPlanGenerator(
            qa_model=qa,
            projector=_projector(bundle.model.config.hidden_size, output_steps=3),
            top_k=TOP_K,
        )
        out = gen("hello", " world")
        assert isinstance(out, LLMTopKLatentOutput)
        assert out.latent.shape == (3, LATENT_DEPTH)
        assert out.ce_loss.ndim == 0
        assert out.topk_ids.shape[-1] == TOP_K

    def test_gradient_flows_to_llm_through_latent(self):
        bundle, qa = _load_qa()
        gen = LLMTopKPlanGenerator(
            qa_model=qa,
            projector=_projector(bundle.model.config.hidden_size, output_steps=3),
            top_k=TOP_K,
        )
        out = gen("hello", " world")
        out.latent.sum().backward()
        has_llm_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in bundle.model.parameters()
        )
        has_projector_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in gen.projector.parameters()
        )
        assert has_llm_grad
        assert has_projector_grad

    def test_rejects_invalid_top_k(self):
        _, qa = _load_qa()
        with pytest.raises(ValueError):
            LLMTopKPlanGenerator(qa_model=qa, projector=_projector(8, 2), top_k=0)


class TestLLMTopKResultGenerator:
    def test_forward_returns_expected_shapes(self):
        bundle, qa = _load_qa()
        gen = LLMTopKResultGenerator(
            qa_model=qa,
            projector=_projector(bundle.model.config.hidden_size, output_steps=2),
            top_k=TOP_K,
        )
        out = gen("compute", " 42")
        assert out.latent.shape == (2, LATENT_DEPTH)
        assert torch.isfinite(out.ce_loss)