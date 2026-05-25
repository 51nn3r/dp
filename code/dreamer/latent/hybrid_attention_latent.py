import torch
from torch import nn
from torch.nn import functional as F

from dreamer.env import State
from dreamer.latent.attention import (
    AttentionPooler,
    AttentionSequenceEncoder,
    AttentionSequenceReconstructor,
)
from dreamer.latent.base import (
    LatentSpace,
    LatentSpec,
    LatentState,
    LatentStep,
    LatentTrace,
    SequenceItem,
    StateReconstruction,
)
from dreamer.latent.features import ArithmeticFeatureExtractor, SequenceItemBuilder
from dreamer.latent.item_types import (
    CELL,
    ITEM_TYPE_TO_ID,
    NUM_ITEM_TYPES,
    PAD,
    PLAN,
    QUERY,
    RESULT,
)
from dreamer.latent.windowing import (
    HybridWindowedItemEncoder,
    WindowSelectionStrategy,
    WindowSpec,
)
from dreamer.traces import EpisodeTrace, StepTrace
from nn.interfaces.embedding_model import EmbeddingModel
from settings import TEXT_FEATURE_DIM


class HybridAttentionReconstructionLoss(nn.Module):
    def forward(
        self,
        reconstruction: StateReconstruction,
        target_item_type_ids: torch.Tensor,
        target_token_ids: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        item_type_loss = F.cross_entropy(
            reconstruction.item_type_logits[target_mask],
            target_item_type_ids[target_mask],
        )
        # BERT-MLM text loss: flatten [B, L_max, M] → [B*L_max*M], ignore_index=-100 skips
        # padded BPE positions and PAD-slot rows (their targets are all -100)
        logits = reconstruction.text_token_logits
        text_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            target_token_ids.reshape(-1),
            ignore_index=-100,
        )
        mask_loss = F.binary_cross_entropy_with_logits(
            reconstruction.mask_logits,
            target_mask.to(reconstruction.mask_logits.dtype),
        )

        return item_type_loss + text_loss + mask_loss


class HybridAttentionLatentSpace(LatentSpace):
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        feature_extractor: ArithmeticFeatureExtractor,
        sequence_item_builder: SequenceItemBuilder,
        window_strategy: WindowSelectionStrategy,
        query_spec: WindowSpec,
        cell_spec: WindowSpec,
        plan_spec: WindowSpec,
        result_spec: WindowSpec,
        embedding_dim: int,
        depth: int,
        n_cells: int,
        local_context_size: int,
        memory_steps: int,
        tokenizer,
        lm_head: nn.Module,
        lm_hidden_size: int,
        max_out_time_steps: int,
        attention_layers: int = 2,
        attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth % attention_heads != 0:
            raise ValueError(
                f"depth must be divisible by attention_heads; "
                f"got depth={depth}, attention_heads={attention_heads}"
            )

        self._spec = LatentSpec(
            local_context_size=local_context_size,
            memory_steps=memory_steps,
            depth=depth,
            n_cells=n_cells,
            num_item_types=NUM_ITEM_TYPES,
            embedding_dim=embedding_dim,
            feature_dim=TEXT_FEATURE_DIM,
            query_steps=query_spec.output_steps,
            cell_steps=cell_spec.output_steps,
            plan_steps=plan_spec.output_steps,
            result_steps=result_spec.output_steps,
        )

        self.embedding_model = embedding_model
        self.feature_extractor = feature_extractor
        self.sequence_item_builder = sequence_item_builder
        self.window_strategy = window_strategy
        self.query_spec = query_spec
        self.cell_spec = cell_spec
        self.plan_spec = plan_spec
        self.result_spec = result_spec

        max_window_steps = max(
            query_spec.output_steps,
            cell_spec.output_steps,
            plan_spec.output_steps,
            result_spec.output_steps,
        )
        self.window_item_encoder = HybridWindowedItemEncoder(
            strategy=window_strategy,
            embedding_model=embedding_model,
            feature_extractor=feature_extractor,
            embedding_dim=embedding_dim,
            feature_dim=TEXT_FEATURE_DIM,
            depth=depth,
            max_window_steps=max_window_steps,
            n_cells=n_cells,
        )
        self.global_position_embedding = nn.Embedding(local_context_size, depth)
        self.encoder = AttentionSequenceEncoder(
            depth=depth,
            n_layers=attention_layers,
            n_heads=attention_heads,
            dropout=dropout,
        )
        self.cell_pooler = AttentionPooler(depth=depth)
        # freeze lm_head (tied with LLM output embeddings) so reconstructor doesn't drift it
        for p in lm_head.parameters():
            p.requires_grad_(False)

        self.tokenizer = tokenizer
        self.max_out_time_steps = max_out_time_steps
        # group layout: query + n_cells cells + plan (always present in z_t; empty plan
        # uses empty text → -100 targets, BERT-MLM contributes no loss for that group)
        group_layout: list[tuple[int, int]] = [(0, query_spec.output_steps)]
        offset = query_spec.output_steps
        for _ in range(n_cells):
            group_layout.append((offset, cell_spec.output_steps))
            offset += cell_spec.output_steps

        group_layout.append((offset, plan_spec.output_steps))
        offset += plan_spec.output_steps
        self.group_layout = tuple(group_layout)
        # state items total slot count (used to enforce local_context_size >= ...)
        self._state_active_slots = offset
        self.reconstructor = AttentionSequenceReconstructor(
            depth=depth,
            num_item_types=NUM_ITEM_TYPES,
            lm_hidden_size=lm_hidden_size,
            lm_head=lm_head,
            max_out_time_steps=max_out_time_steps,
            group_layout=list(self.group_layout),
            bert_layers=attention_layers,
            bert_heads=attention_heads,
            dropout=dropout,
        )
        self.reconstruction_loss_module = HybridAttentionReconstructionLoss()
        # h_0 — learnable initial memory shared across all traces
        self.initial_memory_tokens = nn.Parameter(
            torch.randn(memory_steps, depth) * 0.02,
        )
        # cell_idx → [1, D] via one_hot + Linear (SPEC.md § 1.7)
        self.cell_indicator_proj = nn.Linear(n_cells, depth)

    @property
    def spec(self) -> LatentSpec:
        return self._spec

    def initial_memory(self) -> torch.Tensor:
        return self.initial_memory_tokens

    def encode_cell(self, cell_idx: int) -> torch.Tensor:
        if not 0 <= cell_idx < self._spec.n_cells:
            raise ValueError(f"cell_idx {cell_idx} out of range [0, {self._spec.n_cells})")

        device = self._device()
        one_hot = torch.zeros(self._spec.n_cells, device=device)
        one_hot[cell_idx] = 1.0

        return self.cell_indicator_proj(one_hot).unsqueeze(0)

    def encode_plan_text(self, plan_text: str) -> torch.Tensor:
        tokens, _ = self.window_item_encoder.encode(
            text=plan_text or "",
            item_type=PLAN,
            window_spec=self.plan_spec,
            cell_idx=None,
        )

        return tokens

    def encode_state(self, state: State, plan_text: str | None = None) -> LatentState:
        device = self._device()

        item_tokens, item_mask = self._encode_state_items(state, plan_text)
        z_input, z_mask = self._pad_z(item_tokens, item_mask)
        z_input = z_input + self._global_position(z_input.shape[0], device)
        encoded, global_state = self.encoder(z_input.unsqueeze(0), z_mask.unsqueeze(0))
        z = encoded.squeeze(0)
        global_state = global_state.squeeze(0)
        cells = self._extract_cells(z)
        # h is filled by initial_memory at rollout start, or by WM.transition between steps
        h = self.initial_memory_tokens
        h_mask = torch.ones(self._spec.memory_steps, dtype=torch.bool, device=device)

        return LatentState(
            z=z,
            h=h,
            z_mask=z_mask,
            h_mask=h_mask,
            global_state=global_state,
            cells=cells,
        )

    def encode_step(
        self,
        step: StepTrace,
        next_plan_text: str | None = None,
    ) -> LatentStep:
        prev_latent = self.encode_state(step.prev_state, plan_text=step.plan_text)
        next_latent = self.encode_state(step.next_state, plan_text=next_plan_text)

        plan_tokens, _ = self.window_item_encoder.encode(
            text=step.plan_text,
            item_type=PLAN,
            window_spec=self.plan_spec,
            cell_idx=None,
        )
        # cell latent is a single indicator token [1, D], not the cell-content block
        cell_tokens = self.encode_cell(step.selected_cell_idx)
        result_tokens, _ = self.window_item_encoder.encode(
            text=step.result_text,
            item_type=RESULT,
            window_spec=self.result_spec,
            cell_idx=step.selected_cell_idx,
        )

        return LatentStep(
            prev_state=prev_latent,
            plan=plan_tokens,
            selected_cell=cell_tokens,
            selected_cell_idx=step.selected_cell_idx,
            result=result_tokens,
            next_state=next_latent,
        )

    def encode_trace(self, trace: EpisodeTrace) -> LatentTrace:
        n = len(trace.steps)
        latent_steps = []
        for t, step in enumerate(trace.steps):
            next_plan = trace.steps[t + 1].plan_text if t + 1 < n else None
            latent_steps.append(self.encode_step(step, next_plan_text=next_plan))

        return LatentTrace(
            steps=latent_steps,
            final_state=self.encode_state(trace.final_state, plan_text=None),
        )

    def reconstruct_state(self, latent: LatentState) -> StateReconstruction:
        is_single = latent.z.dim() == 2
        z = latent.z.unsqueeze(0) if is_single else latent.z
        z_mask = latent.z_mask.unsqueeze(0) if is_single else latent.z_mask
        recon = self.reconstructor(z, z_mask)
        if not is_single:
            return recon

        return StateReconstruction(
            item_type_logits=recon.item_type_logits.squeeze(0),
            text_token_logits=recon.text_token_logits.squeeze(0),
            mask_logits=recon.mask_logits.squeeze(0) if recon.mask_logits is not None else None,
        )

    def reconstruction_loss(
        self,
        reconstruction: StateReconstruction,
        target: State,
        plan_text: str | None = None,
    ) -> torch.Tensor:
        device = self._device()
        item_types, _ = self._flatten_state_windows(target, plan_text)

        target_item_type_ids = torch.as_tensor(
            [ITEM_TYPE_TO_ID[it] for it in item_types],
            dtype=torch.long,
            device=device,
        )
        target_token_ids = self._tokenize_groups(target, plan_text, device)
        target_mask = torch.as_tensor(
            [it != PAD for it in item_types],
            dtype=torch.bool,
            device=device,
        )

        return self.reconstruction_loss_module(
            reconstruction=reconstruction,
            target_item_type_ids=target_item_type_ids,
            target_token_ids=target_token_ids,
            target_mask=target_mask,
        )

    def _state_items_with_plan(
        self,
        state: State,
        plan_text: str | None,
    ) -> list[SequenceItem]:
        items = list(self.sequence_item_builder.state_to_items(state))
        items.append(SequenceItem(item_type=PLAN, text=plan_text or ""))
        return items

    def _tokenize_groups(
        self,
        state: State,
        plan_text: str | None,
        device: torch.device,
    ) -> torch.Tensor:
        # one row per group (query + n_cells + plan), padded to max_out_time_steps with -100
        m = self.max_out_time_steps
        items = self._state_items_with_plan(state, plan_text)
        rows = torch.full((len(self.group_layout), m), -100, dtype=torch.long, device=device)
        for g, item in enumerate(items[:len(self.group_layout)]):
            if not item.text:
                continue

            ids = self.tokenizer.encode(item.text, add_special_tokens=False)
            if not ids:
                continue

            n = min(len(ids), m)
            rows[g, :n] = torch.as_tensor(ids[:n], dtype=torch.long, device=device)

        return rows

    def _encode_state_items(
        self,
        state: State,
        plan_text: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        items = self._state_items_with_plan(state, plan_text)
        token_blocks: list[torch.Tensor] = []
        mask_blocks: list[torch.Tensor] = []
        for item in items:
            spec, cell_idx = self._state_item_spec_and_cell(item)
            tokens, mask = self.window_item_encoder.encode(
                text=item.text,
                item_type=item.item_type,
                window_spec=spec,
                cell_idx=cell_idx,
            )
            token_blocks.append(tokens)
            mask_blocks.append(mask)

        return torch.cat(token_blocks, dim=0), torch.cat(mask_blocks, dim=0)

    def _flatten_state_windows(
        self,
        state: State,
        plan_text: str | None,
    ) -> tuple[list[str], list[str]]:
        items = self._state_items_with_plan(state, plan_text)
        item_types: list[str] = []
        texts: list[str] = []
        for item in items:
            spec, _ = self._state_item_spec_and_cell(item)
            windows = self.window_strategy.split(item.text, spec)
            item_types.extend([item.item_type] * len(windows))
            texts.extend(w.text for w in windows)

        target_size = self._spec.local_context_size
        if len(item_types) > target_size:
            item_types = item_types[:target_size]
            texts = texts[:target_size]
        elif len(item_types) < target_size:
            n_pad = target_size - len(item_types)
            item_types.extend([PAD] * n_pad)
            texts.extend([""] * n_pad)

        return item_types, texts

    def _state_item_spec_and_cell(self, item: SequenceItem) -> tuple[WindowSpec, int | None]:
        if item.item_type == QUERY:
            return self.query_spec, None

        if item.item_type == CELL:
            return self.cell_spec, item.cell_idx

        if item.item_type == PLAN:
            return self.plan_spec, None

        raise ValueError(f"unexpected item_type from state_to_items: {item.item_type!r}")

    def _pad_z(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._pad_to(tokens, mask, self._spec.local_context_size)

    @staticmethod
    def _pad_to(
        tokens: torch.Tensor,
        mask: torch.Tensor,
        target_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur = tokens.shape[0]
        if cur == target_size:
            return tokens, mask

        if cur > target_size:
            return tokens[:target_size], mask[:target_size]

        n_pad = target_size - cur
        pad_tokens = torch.zeros(
            n_pad, tokens.shape[1], device=tokens.device, dtype=tokens.dtype,
        )
        pad_mask = torch.zeros(n_pad, dtype=torch.bool, device=mask.device)

        return torch.cat([tokens, pad_tokens], dim=0), torch.cat([mask, pad_mask], dim=0)

    def _global_position(self, length: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(length, dtype=torch.long, device=device)
        return self.global_position_embedding(positions)

    def _extract_cells(self, z: torch.Tensor) -> torch.Tensor:
        T_q = self._spec.query_steps
        T_c = self._spec.cell_steps
        C = self._spec.n_cells
        cell_tokens = z[T_q:T_q + C * T_c].reshape(C, T_c, self._spec.depth)
        cell_mask = torch.ones(C, T_c, dtype=torch.bool, device=z.device)

        return self.cell_pooler(cell_tokens, cell_mask)

    def _cell_start(self, cell_idx: int) -> int:
        return self._spec.query_steps + cell_idx * self._spec.cell_steps

    def _cell_end(self, cell_idx: int) -> int:
        return self._cell_start(cell_idx) + self._spec.cell_steps

    def _extract_cell_token_block(self, z: torch.Tensor, cell_idx: int) -> torch.Tensor:
        return z[self._cell_start(cell_idx):self._cell_end(cell_idx)]

    def _device(self) -> torch.device:
        return self.global_position_embedding.weight.device