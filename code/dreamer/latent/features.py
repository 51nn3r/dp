import math
import re

import torch

from dreamer.env import State
from dreamer.latent.base import SequenceItem
from dreamer.latent.item_types import CELL, PLAN, QUERY, RESULT
from dreamer.traces import EpisodeTrace


# TODO: feature normalization (log-scale, standardize); raw values are good enough for the first pipeline.
class ArithmeticFeatureExtractor:
    # A leading minus is only part of a number when not preceded by a word char or ')';
    # otherwise it is a binary operator and the number is unsigned.
    _NUMBER_RE = re.compile(r"(?:(?<![\w)])-)?\d+(?:\.\d+)?")
    _BINARY_OPERATOR_RE = re.compile(r"(?<=[\d)])[+\-*/]")
    _WHITESPACE_RE = re.compile(r"\s+")

    def extract_query_features(self, query: str) -> torch.Tensor:
        return self._features_from_text(query)

    def extract_text_features(self, text: str) -> torch.Tensor:
        return self._features_from_text(text)

    def extract_cell_features(self, cell_text: str) -> torch.Tensor:
        stripped = cell_text.strip()
        is_empty = stripped == ""

        try:
            numeric_value = float(stripped)
            is_number = True
        except ValueError:
            numeric_value = 0.0
            is_number = False

        return torch.as_tensor([
            float(is_empty),
            float(is_number),
            numeric_value,
            math.log1p(abs(numeric_value)) if is_number else 0.0,
            math.copysign(1.0, numeric_value) if is_number and numeric_value != 0.0 else 0.0,
        ], dtype=torch.float32)

    def _features_from_text(self, text: str) -> torch.Tensor:
        numbers = [float(n) for n in self._NUMBER_RE.findall(text)]
        compact = self._WHITESPACE_RE.sub("", text)
        operators = self._BINARY_OPERATOR_RE.findall(compact)

        return torch.as_tensor([
            float(len(numbers)),
            float(len(operators)),
            float(text.count("(")),
            float(text.count(")")),
            float(len(text)),
            sum(numbers) if numbers else 0.0,
            max(numbers) if numbers else 0.0,
            min(numbers) if numbers else 0.0,
        ], dtype=torch.float32)


class SequenceItemBuilder:
    def state_to_items(self, state: State) -> list[SequenceItem]:
        items: list[SequenceItem] = [
            SequenceItem(item_type=QUERY, text=state.query, step_idx=state.step_idx),
        ]

        for cell_idx, cell_text in enumerate(state.cells):
            items.append(SequenceItem(
                item_type=CELL,
                text=cell_text,
                cell_idx=cell_idx,
                step_idx=state.step_idx,
            ))

        return items

    def trace_to_items(self, trace: EpisodeTrace) -> list[SequenceItem]:
        items: list[SequenceItem] = []

        for step in trace.steps:
            items.extend(self.state_to_items(step.prev_state))
            step_idx = step.prev_state.step_idx
            items.append(SequenceItem(
                item_type=PLAN,
                text=step.plan_text,
                step_idx=step_idx,
            ))
            items.append(SequenceItem(
                item_type=RESULT,
                text=step.result_text,
                step_idx=step_idx,
                cell_idx=step.selected_cell_idx,
            ))

        items.extend(self.state_to_items(trace.final_state))

        return items
