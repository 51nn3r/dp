import torch


class EmbeddingModel:
    def embed(self, texts: list[str]) -> torch.Tensor:
        raise NotImplementedError