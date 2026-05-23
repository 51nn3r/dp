import torch
from torch.nn import functional as F

from nn.interfaces.embedding_model import EmbeddingModel
from nn.providers.local.local_model_loader import LocalModelBundle


_POOLING_MODES = frozenset({"mean", "cls", "last"})


class LocalEmbeddingModel(EmbeddingModel):
    def __init__(
        self,
        bundle: LocalModelBundle,
        pooling: str = "mean",
        normalize: bool = False,
        max_length: int = 512,
    ):
        if pooling not in _POOLING_MODES:
            raise ValueError(
                f"unknown pooling: {pooling!r}; supported: {sorted(_POOLING_MODES)}"
            )
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")

        self.bundle = bundle
        self.pooling = pooling
        self.normalize = normalize
        self.max_length = max_length

    @property
    def embedding_dim(self) -> int:
        return self.bundle.model.config.hidden_size

    def embed(self, texts: list[str]) -> torch.Tensor:
        if not texts:
            raise ValueError("texts must be non-empty")

        tokenizer = self.bundle.tokenizer
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.bundle.device)
        attention_mask = enc["attention_mask"].to(self.bundle.device)

        with torch.no_grad():
            outputs = self.bundle.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[-1]

        if self.pooling == "mean":
            pooled = self._mean_pool(hidden, attention_mask)
        elif self.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            pooled = self._last_pool(hidden, attention_mask)

        if self.normalize:
            pooled = F.normalize(pooled, dim=-1)

        # layer-norm per token: aligns LLM embedding scale (~100) with downstream LN'd
        # latent activations (~1), so reconstructor MSE stays bounded
        pooled = F.layer_norm(pooled, (pooled.shape[-1],))
        # cast to float32 — downstream latent-space layers are float32 even when LLM is float16
        return pooled.detach().to(torch.float32)

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(hidden.dtype)

        return (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1)

    @staticmethod
    def _last_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        last_idx = mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)

        return hidden[batch_idx, last_idx]