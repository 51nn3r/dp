from dataclasses import dataclass, field

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalModelBundle:
    model: object
    tokenizer: object
    device: torch.device
    model_name_or_path: str
    metadata: dict = field(default_factory=dict)


class LocalModelLoader:
    def load_causal_lm(
        self,
        model_name_or_path: str,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        trust_remote_code: bool = False,
        **kwargs,
    ) -> LocalModelBundle:
        return self._load(
            AutoModelForCausalLM,
            model_name_or_path=model_name_or_path,
            device=device,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            kind="causal_lm",
            **kwargs,
        )

    def load_embedding_model(
        self,
        model_name_or_path: str,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        trust_remote_code: bool = False,
        **kwargs,
    ) -> LocalModelBundle:
        return self._load(
            AutoModel,
            model_name_or_path=model_name_or_path,
            device=device,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            kind="embedding",
            **kwargs,
        )

    def _load(
        self,
        model_cls,
        *,
        model_name_or_path: str,
        device: str | torch.device | None,
        dtype: str | torch.dtype | None,
        trust_remote_code: bool,
        kind: str,
        **kwargs,
    ) -> LocalModelBundle:
        resolved_device = self._resolve_device(device)
        resolved_dtype = self._resolve_dtype(dtype, resolved_device)

        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        model = model_cls.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=resolved_dtype,
            **kwargs,
        )
        model.to(resolved_device)
        model.eval()

        return LocalModelBundle(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            model_name_or_path=model_name_or_path,
            metadata={"kind": kind, "dtype": str(resolved_dtype)},
        )

    @staticmethod
    def _resolve_device(device: str | torch.device | None) -> torch.device:
        if isinstance(device, torch.device):
            return device
        if device is None or device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

        return torch.device(device)

    @staticmethod
    def _resolve_dtype(
        dtype: str | torch.dtype | None,
        device: torch.device,
    ) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype is None or dtype == "auto":
            return torch.float16 if device.type == "cuda" else torch.float32

        mapping = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype not in mapping:
            raise ValueError(f"unsupported dtype: {dtype!r}; supported: {sorted(mapping)}")

        return mapping[dtype]