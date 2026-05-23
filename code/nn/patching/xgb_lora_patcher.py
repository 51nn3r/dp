import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True, kw_only=True)
class XGBLoRAConfig:
    rank: int
    alpha: float = 1.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    train_base: bool = False
    gate_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not 0 <= self.dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.gate_scale <= 0:
            raise ValueError(f"gate_scale must be > 0, got {self.gate_scale}")


class XGBLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, config: XGBLoRAConfig):
        super().__init__()
        self.base = base
        self.rank = config.rank
        self.scale = config.alpha / config.rank
        self.gate_scale = config.gate_scale
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        # LoRA params live in fp32 for Adam stability even when base is fp16 —
        # fp16 LoRA + Adam reliably blows up after 1-2 steps on Qwen-class models
        device = base.weight.device
        self.lora_a = nn.Linear(
            base.in_features, config.rank, bias=False, device=device, dtype=torch.float32,
        )
        self.lora_b = nn.Linear(
            config.rank, base.out_features, bias=False, device=device, dtype=torch.float32,
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.gate: torch.Tensor | float = 1.0

    def set_gate(self, gate: torch.Tensor | float) -> None:
        self.gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # LoRA path: x → fp32 → lora_a → lora_b → cast back to base dtype
        x_fp32 = self.dropout(x).to(dtype=torch.float32)
        lora_out = self.scale * self.lora_b(self.lora_a(x_fp32))
        if isinstance(self.gate, torch.Tensor):
            lora_out = lora_out * self.gate.to(dtype=lora_out.dtype)
        else:
            lora_out = lora_out * self.gate

        return base_out + (self.gate_scale * lora_out).to(dtype=base_out.dtype)


class XGBLoRAPatcher:
    _STATE_ATTR = "_xgb_lora_patch_state"

    def apply(self, model: nn.Module, config: XGBLoRAConfig) -> None:
        if hasattr(model, self._STATE_ATTR):
            raise RuntimeError("XGBLoRAPatcher.apply: model already has active XGBLoRA state")

        originals: dict[str, nn.Linear] = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear) and self._is_target(name, config.target_modules)
        }

        prev_requires_grad: dict[str, bool] = {}
        if not config.train_base:
            for name, param in model.named_parameters():
                prev_requires_grad[name] = param.requires_grad

        for name, original in originals.items():
            # do NOT .to(dtype=base.dtype) here — that would also cast LoRA weights to fp16
            patched = XGBLoRALinear(original, config)
            self._set_module(model, name, patched)

        if not config.train_base:
            for name, param in model.named_parameters():
                if "lora_a" in name or "lora_b" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        setattr(model, self._STATE_ATTR, {
            "originals": originals,
            "config": config,
            "prev_requires_grad": prev_requires_grad,
        })

    def remove(self, model: nn.Module) -> None:
        state = getattr(model, self._STATE_ATTR, None)
        if state is None:
            raise RuntimeError("XGBLoRAPatcher.remove: model has no active XGBLoRA state")

        for name, original in state["originals"].items():
            self._set_module(model, name, original)

        prev = state["prev_requires_grad"]
        if prev:
            for name, param in model.named_parameters():
                if name in prev:
                    param.requires_grad = prev[name]

        delattr(model, self._STATE_ATTR)

    def set_gate(self, model: nn.Module, gate: torch.Tensor | float) -> None:
        any_patched = False
        for module in model.modules():
            if isinstance(module, XGBLoRALinear):
                module.set_gate(gate)
                any_patched = True

        if not any_patched:
            raise RuntimeError("XGBLoRAPatcher.set_gate: model has no XGBLoRALinear modules")

    def trainable_parameters(self, model: nn.Module) -> list[nn.Parameter]:
        return [p for p in model.parameters() if p.requires_grad]

    @staticmethod
    def _is_target(name: str, targets: tuple[str, ...]) -> bool:
        leaf = name.rsplit(".", 1)[-1] if "." in name else name

        return leaf in targets

    @staticmethod
    def _set_module(model: nn.Module, name: str, new_module: nn.Module) -> None:
        if "." not in name:
            setattr(model, name, new_module)
            return

        parent_name, leaf = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, leaf, new_module)