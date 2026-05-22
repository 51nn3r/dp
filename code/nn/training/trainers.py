import torch
from torch import nn

from nn.patching.lora_patcher import LoRAPatcher


class SupervisedTextTrainer:
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        optimizer: torch.optim.Optimizer,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer

    def train_step(
        self,
        prompts: list[str],
        targets: list[str],
        max_length: int = 512,
    ) -> dict:
        if not prompts:
            raise ValueError("prompts must be non-empty")
        if len(prompts) != len(targets):
            raise ValueError(
                f"prompts and targets must have the same length, "
                f"got {len(prompts)} and {len(targets)}"
            )
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        input_ids, attention_mask, labels = self._encode_batch(prompts, targets, max_length)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": float(loss.detach().item())}

    def _encode_batch(
        self,
        prompts: list[str],
        targets: list[str],
        max_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = next(self.model.parameters()).device
        pad_id = self.tokenizer.pad_token_id

        input_lists: list[list[int]] = []
        label_lists: list[list[int]] = []
        for prompt, target in zip(prompts, targets):
            prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = self.tokenizer(prompt + target, add_special_tokens=False)["input_ids"]
            full_ids = full_ids[:max_length]
            n_prompt = min(len(prompt_ids), len(full_ids))
            labels = [-100] * n_prompt + list(full_ids[n_prompt:])
            input_lists.append(list(full_ids))
            label_lists.append(labels)

        if not any(label != -100 for labels in label_lists for label in labels):
            raise ValueError("batch has no target tokens after truncation")

        max_len = max(len(x) for x in input_lists)
        masks: list[list[int]] = []
        for i, ids in enumerate(input_lists):
            pad_count = max_len - len(ids)
            input_lists[i] = ids + [pad_id] * pad_count
            label_lists[i] = label_lists[i] + [-100] * pad_count
            masks.append([1] * len(ids) + [0] * pad_count)

        input_ids = torch.tensor(input_lists, dtype=torch.long, device=device)
        attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
        labels = torch.tensor(label_lists, dtype=torch.long, device=device)

        return input_ids, attention_mask, labels


class LoRATrainer:
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        patcher: LoRAPatcher,
        optimizer: torch.optim.Optimizer,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.patcher = patcher
        self._inner = SupervisedTextTrainer(model, tokenizer, optimizer)

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._inner.optimizer

    def train_step(
        self,
        prompts: list[str],
        targets: list[str],
        max_length: int = 512,
    ) -> dict:
        return self._inner.train_step(prompts, targets, max_length)