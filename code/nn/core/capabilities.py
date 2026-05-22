from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    can_embed: bool = False
    can_answer: bool = False
    can_generate: bool = False

    supports_logits: bool = False
    supports_topk: bool = False
    supports_hidden_states: bool = False
    supports_embedding_gradients: bool = False

    supports_training: bool = False
    supports_lora: bool = False
    supports_xgb_lora: bool = False