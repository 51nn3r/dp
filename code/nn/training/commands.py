import json
from pathlib import Path

import torch

from nn.patching.lora_patcher import LoRAConfig, LoRAPatcher
from nn.patching.xgb_lora_patcher import XGBLoRAConfig, XGBLoRAPatcher
from nn.providers.local.local_model_loader import LocalModelBundle, LocalModelLoader
from nn.training.trainers import LoRATrainer, SupervisedTextTrainer


def train_supervised_text(config: dict) -> dict:
    bundle = _load_bundle(config)
    bundle.model.train()
    examples = _load_dataset(config["dataset"]["path"])
    optimizer = _build_optimizer(bundle.model.parameters(), config.get("optimizer", {}))
    trainer = SupervisedTextTrainer(bundle.model, bundle.tokenizer, optimizer)

    losses = _run_training(trainer, examples, config)
    checkpoint = _save_checkpoint(bundle, config.get("checkpoint_dir"))

    return _build_metrics(losses, checkpoint)


def train_lora(config: dict) -> dict:
    patch_cfg = config["patch"]
    lora_config = LoRAConfig(
        rank=patch_cfg["rank"],
        alpha=patch_cfg.get("alpha", 1.0),
        dropout=patch_cfg.get("dropout", 0.0),
        target_modules=tuple(patch_cfg.get("target_modules", ("q_proj", "v_proj"))),
        train_base=patch_cfg.get("train_base", False),
    )

    return _train_with_patcher(config, LoRAPatcher(), lora_config)


def train_xgb_lora(config: dict) -> dict:
    patch_cfg = config["patch"]
    xgb_config = XGBLoRAConfig(
        rank=patch_cfg["rank"],
        alpha=patch_cfg.get("alpha", 1.0),
        dropout=patch_cfg.get("dropout", 0.0),
        target_modules=tuple(patch_cfg.get("target_modules", ("q_proj", "v_proj"))),
        train_base=patch_cfg.get("train_base", False),
        gate_scale=patch_cfg.get("gate_scale", 1.0),
    )

    return _train_with_patcher(config, XGBLoRAPatcher(), xgb_config)


def _train_with_patcher(config: dict, patcher, patch_config) -> dict:
    bundle = _load_bundle(config)
    bundle.model.train()
    patcher.apply(bundle.model, patch_config)

    try:
        examples = _load_dataset(config["dataset"]["path"])
        optimizer = _build_optimizer(
            patcher.trainable_parameters(bundle.model),
            config.get("optimizer", {}),
        )
        trainer = LoRATrainer(bundle.model, bundle.tokenizer, patcher, optimizer)
        losses = _run_training(trainer, examples, config)
    finally:
        patcher.remove(bundle.model)

    # Adapter checkpoint save is intentionally not implemented yet:
    # save_pretrained on a patched model would dump LoRALinear wrappers, not a clean adapter.
    return _build_metrics(losses, checkpoint=None)


def _load_bundle(config: dict) -> LocalModelBundle:
    model_cfg = config["model"]

    return LocalModelLoader().load_causal_lm(
        model_name_or_path=model_cfg["name_or_path"],
        device=model_cfg.get("device"),
        dtype=model_cfg.get("dtype"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )


def _load_dataset(path: str) -> list[tuple[str, str]]:
    text = Path(path).read_text()
    examples: list[tuple[str, str]] = []
    for line_idx, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if "prompt" not in record or "target" not in record:
            raise ValueError(
                f"dataset row {line_idx} missing 'prompt' or 'target' key"
            )
        examples.append((record["prompt"], record["target"]))

    if not examples:
        raise ValueError(f"dataset is empty: {path}")

    return examples


def _build_optimizer(params, optimizer_cfg: dict) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        params,
        lr=optimizer_cfg.get("lr", 1e-4),
        weight_decay=optimizer_cfg.get("weight_decay", 0.0),
    )


def _run_training(trainer, examples: list[tuple[str, str]], config: dict) -> list[float]:
    training_cfg = config.get("training", {})
    epochs = training_cfg.get("epochs", 1)
    batch_size = training_cfg.get("batch_size", 4)
    max_length = training_cfg.get("max_length", 512)

    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    losses: list[float] = []
    for _ in range(epochs):
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start + batch_size]
            prompts = [p for p, _ in chunk]
            targets = [t for _, t in chunk]
            metrics = trainer.train_step(prompts, targets, max_length=max_length)
            losses.append(metrics["loss"])

    return losses


def _save_checkpoint(bundle: LocalModelBundle, checkpoint_dir: str | None) -> str | None:
    if checkpoint_dir is None:
        return None

    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    bundle.model.save_pretrained(path)
    bundle.tokenizer.save_pretrained(path)

    return str(path)


def _build_metrics(losses: list[float], checkpoint: str | None) -> dict:
    return {
        "n_steps": len(losses),
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "checkpoint": checkpoint,
    }