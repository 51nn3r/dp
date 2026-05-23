import torch
from torch.nn import functional as F

from nn.interfaces.qa_model import QAModel
from nn.providers.local.local_model_loader import LocalModelBundle
from nn.schemas.generation import (
    DifferentiableGenerationResult,
    GenerationRequest,
    GenerationResult,
)


class LocalQAModel(QAModel):
    def __init__(
        self,
        bundle: LocalModelBundle,
        default_max_new_tokens: int = 64,
        default_temperature: float = 1.0,
        system_prompt: str | None = None,
        max_batch: int | None = None,
    ):
        if default_max_new_tokens < 1:
            raise ValueError(
                f"default_max_new_tokens must be >= 1, got {default_max_new_tokens}"
            )
        if default_temperature < 0:
            raise ValueError(
                f"default_temperature must be >= 0, got {default_temperature}"
            )

        if max_batch is not None and max_batch < 1:
            raise ValueError(f"max_batch must be >= 1, got {max_batch}")

        self.bundle = bundle
        self.default_max_new_tokens = default_max_new_tokens
        self.default_temperature = default_temperature
        self.system_prompt = system_prompt
        # hard cap on how many prompts ever reach model.generate / model.forward at once
        self.max_batch = max_batch

    def _wrap_chat(self, prompt: str) -> str:
        # wrap user prompt in the instruct chat template if the tokenizer ships one
        tokenizer = self.bundle.tokenizer
        if getattr(tokenizer, "chat_template", None) is None:
            return prompt

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        messages.append({"role": "user", "content": prompt})
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    def answer(self, question: str, context: str | None = None) -> str:
        prompt = question if context is None else f"{context}\n\n{question}"
        result = self.generate(GenerationRequest(
            prompt=prompt,
            max_new_tokens=self.default_max_new_tokens,
            temperature=self.default_temperature,
        ))

        return result.text

    def batch_answer(self, prompts: list[str]) -> list[str]:
        if not prompts:
            return []

        # split into micro-batches so model.generate never sees more than max_batch at once
        if self.max_batch is not None and len(prompts) > self.max_batch:
            out: list[str] = []
            for start in range(0, len(prompts), self.max_batch):
                out.extend(self._batch_answer_chunk(prompts[start:start + self.max_batch]))

            return out

        return self._batch_answer_chunk(prompts)

    def _batch_answer_chunk(self, prompts: list[str]) -> list[str]:
        tokenizer = self.bundle.tokenizer
        model = self.bundle.model
        device = self.bundle.device

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        wrapped = [self._wrap_chat(p) for p in prompts]
        # causal LM needs left padding so the last real token sits on the right edge
        original_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            enc = tokenizer(
                wrapped,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
        finally:
            tokenizer.padding_side = original_side

        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]
        do_sample = self.default_temperature > 0
        temperature = self.default_temperature if do_sample else 1.0

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.default_max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = outputs.sequences[:, prompt_len:]
        return tokenizer.batch_decode(generated, skip_special_tokens=True)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {request.max_new_tokens}")
        if request.return_topk and request.top_k is not None and request.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {request.top_k}")

        tokenizer = self.bundle.tokenizer
        model = self.bundle.model
        device = self.bundle.device

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        wrapped_prompt = self._wrap_chat(request.prompt)
        inputs = tokenizer(wrapped_prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        need_scores = request.return_logits or request.return_topk
        do_sample = request.temperature > 0
        temperature = request.temperature if do_sample else 1.0

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                return_dict_in_generate=True,
                output_scores=need_scores,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = outputs.sequences[0, prompt_len:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        logits = None
        topk_ids = None
        topk_logits = None
        topk_probs = None

        if need_scores:
            all_logits = torch.stack([s[0] for s in outputs.scores], dim=0)
            if request.return_logits:
                logits = all_logits.detach()
            if request.return_topk:
                k = request.top_k if request.top_k is not None else 20
                k = min(k, all_logits.shape[-1])
                tk_logits, tk_ids = all_logits.topk(k=k, dim=-1)
                topk_logits = tk_logits.detach()
                topk_ids = tk_ids.detach()
                topk_probs = F.softmax(tk_logits, dim=-1).detach()

        return GenerationResult(
            text=text,
            token_ids=generated_ids.tolist(),
            logits=logits,
            topk_ids=topk_ids,
            topk_probs=topk_probs,
            topk_logits=topk_logits,
        )

    def forward_topk_embeddings(
        self,
        prompt: str,
        target_text: str,
        top_k: int = 20,
    ) -> DifferentiableGenerationResult:
        if not prompt:
            raise ValueError("prompt must be non-empty")
        if not target_text:
            raise ValueError("target_text must be non-empty")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        tokenizer = self.bundle.tokenizer
        model = self.bundle.model
        device = self.bundle.device

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        # chat-wrap the prompt so prompt+target sits inside the assistant turn
        wrapped_prompt = self._wrap_chat(prompt)
        prompt_ids = tokenizer(wrapped_prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

        if not prompt_ids:
            raise ValueError("prompt tokenizes to empty sequence")
        if not target_ids:
            raise ValueError("target_text tokenizes to empty sequence")

        input_ids = torch.tensor(
            [prompt_ids + target_ids], dtype=torch.long, device=device,
        )
        attention_mask = torch.ones_like(input_ids)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        full_logits = outputs.logits

        prompt_len = len(prompt_ids)
        target_len = len(target_ids)
        target_logits = full_logits[0, prompt_len - 1:prompt_len - 1 + target_len, :]
        target_token_ids = torch.tensor(target_ids, dtype=torch.long, device=device)

        ce_loss = F.cross_entropy(target_logits, target_token_ids)

        k = min(top_k, target_logits.shape[-1])
        topk_logits, topk_ids = target_logits.topk(k=k, dim=-1)
        topk_probs = F.softmax(topk_logits, dim=-1)

        embedding_layer = model.get_input_embeddings()
        topk_embeds = embedding_layer(topk_ids)
        soft_embeddings = (topk_embeds * topk_probs.unsqueeze(-1)).sum(dim=-2)

        return DifferentiableGenerationResult(
            target_token_ids=target_token_ids,
            logits=target_logits,
            topk_ids=topk_ids,
            topk_logits=topk_logits,
            topk_probs=topk_probs,
            soft_embeddings=soft_embeddings,
            ce_loss=ce_loss,
        )