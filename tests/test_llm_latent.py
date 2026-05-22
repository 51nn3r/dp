import pytest
import torch

from dreamer.llm_latent import SoftTokenLatentProjector


class TestSoftTokenLatentProjector:
    def test_forward_shape(self):
        proj = SoftTokenLatentProjector(input_dim=8, depth=16, output_steps=4)
        out = proj(torch.randn(6, 8))
        assert out.shape == (4, 16)

    def test_handles_single_token_input(self):
        proj = SoftTokenLatentProjector(input_dim=8, depth=16, output_steps=4)
        out = proj(torch.randn(1, 8))
        assert out.shape == (4, 16)

    def test_gradient_flows_through_soft_embeddings(self):
        torch.manual_seed(0)
        proj = SoftTokenLatentProjector(input_dim=8, depth=16, output_steps=4)
        x = torch.randn(6, 8, requires_grad=True)
        proj(x).sum().backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    def test_rejects_invalid_input_dim(self):
        with pytest.raises(ValueError):
            SoftTokenLatentProjector(input_dim=0, depth=16, output_steps=4)

    def test_rejects_invalid_output_steps(self):
        with pytest.raises(ValueError):
            SoftTokenLatentProjector(input_dim=8, depth=16, output_steps=0)

    def test_rejects_indivisible_depth(self):
        with pytest.raises(ValueError):
            SoftTokenLatentProjector(input_dim=8, depth=10, output_steps=4, attention_heads=4)

    def test_rejects_wrong_input_dim(self):
        proj = SoftTokenLatentProjector(input_dim=8, depth=16, output_steps=4)
        with pytest.raises(ValueError):
            proj(torch.randn(6, 7))

    def test_rejects_non_2d_input(self):
        proj = SoftTokenLatentProjector(input_dim=8, depth=16, output_steps=4)
        with pytest.raises(ValueError):
            proj(torch.randn(2, 6, 8))