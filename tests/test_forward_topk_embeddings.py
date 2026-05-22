import pytest
import torch

from nn.patching.xgb_lora_patcher import XGBLoRAConfig, XGBLoRAPatcher
from nn.providers.local.local_model_loader import LocalModelLoader
from nn.providers.local.local_qa_model import LocalQAModel


TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _load_bundle():
    try:
        return LocalModelLoader().load_causal_lm(
            TINY_LLAMA, device="cpu", dtype="float32",
        )
    except Exception as exc:
        pytest.skip(f"tiny Llama unavailable: {exc}")


def test_forward_topk_embeddings_returns_expected_shapes():
    bundle = _load_bundle()
    qa = LocalQAModel(bundle)
    result = qa.forward_topk_embeddings(prompt="hello", target_text=" world", top_k=4)

    target_len = result.target_token_ids.shape[0]
    embedding_dim = bundle.model.config.hidden_size
    vocab_size = bundle.model.config.vocab_size

    assert result.logits.shape == (target_len, vocab_size)
    assert result.topk_ids.shape == (target_len, 4)
    assert result.topk_probs.shape == (target_len, 4)
    assert result.soft_embeddings.shape == (target_len, embedding_dim)
    assert result.ce_loss.ndim == 0
    assert torch.isfinite(result.ce_loss)


def test_soft_embeddings_carry_gradient_to_full_model():
    bundle = _load_bundle()
    qa = LocalQAModel(bundle)
    result = qa.forward_topk_embeddings(prompt="hello", target_text=" world", top_k=4)

    result.soft_embeddings.sum().backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in bundle.model.parameters()
    )
    assert has_grad


def test_ce_loss_carries_gradient_through_xgblora():
    bundle = _load_bundle()
    patcher = XGBLoRAPatcher()
    patcher.apply(bundle.model, XGBLoRAConfig(
        rank=2, target_modules=("q_proj", "v_proj"),
    ))
    try:
        qa = LocalQAModel(bundle)
        result = qa.forward_topk_embeddings(prompt="hello", target_text=" world", top_k=4)
        result.ce_loss.backward()

        trainable = patcher.trainable_parameters(bundle.model)
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
        assert has_grad
    finally:
        patcher.remove(bundle.model)