import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import combinations, product
from math import factorial

import torch

from shapley.types import (
    ActionComponentMask,
    ActionScenario,
    StepActionScenario,
)


ScenarioId = str

# steps tuple is used as cache key (one entry per create_scenarios call)
_CacheKey = tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ComputorConfig:
    dtype: torch.dtype = torch.float32


@dataclass(frozen=True, slots=True, kw_only=True)
class ExactConfig(ComputorConfig):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class MonteCarloConfig(ComputorConfig):
    n_groups: int
    seed: int = 0
    wrappee: "AbstractShapleyComputor | None" = None


@dataclass(frozen=True, slots=True, kw_only=True)
class HierarchicalConfig(ComputorConfig):
    groups_per_level: int
    wrappee: "AbstractShapleyComputor | None" = None


class AbstractShapleyComputor(ABC):
    def __init__(self, config: ComputorConfig):
        self._config = config
        # wrappee may be None — populated by self-init when a block of size > 1 appears
        self._wrappee: "AbstractShapleyComputor | None" = getattr(config, "wrappee", None)
        # one entry per (steps,) — needed for recursive calls on different blocks
        self._cache: dict[_CacheKey, dict] = {}

    @abstractmethod
    def _partition(self, steps: list[int]) -> list[list[int]]: ...

    def clear_cache(self) -> None:
        self._cache.clear()
        if self._wrappee is not None:
            self._wrappee.clear_cache()

    def create_scenarios(self, steps: list[int]) -> list[ActionScenario]:
        steps_tuple = tuple(steps)
        if len(set(steps_tuple)) != len(steps_tuple):
            raise ValueError(f"steps must be unique, got {steps}")

        # ask subclass for a partition into groups
        groups = self._partition(list(steps_tuple))
        collected = [s for g in groups for s in g]
        if set(collected) != set(steps_tuple) or len(collected) != len(steps_tuple):
            raise RuntimeError(f"_partition lost or duplicated steps: {groups}")

        # if any group still has >1 element and no wrappee given, self-init same kind
        has_multi_block = any(len(g) > 1 for g in groups)
        if has_multi_block and self._wrappee is None:
            self._wrappee = self.__class__(self._config)

        # outer scenarios: 2^k coalitions where each "player" is a whole group
        outer_id_for_mask: dict[tuple[bool, ...], str] = {}
        all_scenarios: list[ActionScenario] = []
        for outer_mask in product([False, True], repeat=len(groups)):
            enabled = self._enabled_from_mask(groups, outer_mask)
            sid = self._scenario_id(enabled)
            outer_id_for_mask[outer_mask] = sid
            all_scenarios.append(self._make_scenario(steps_tuple, enabled, sid))

        # inner scenarios via wrappee — one sub-problem per multi-element block
        inner_meta_per_block: dict[int, dict] = {}
        if self._wrappee is not None:
            for j, block in enumerate(groups):
                if len(block) < 2:
                    continue

                # background = all steps from other blocks (kept enabled)
                background: set[int] = set()
                for k, other_block in enumerate(groups):
                    if k != j:
                        background.update(other_block)

                wrappee_scenarios = self._wrappee.create_scenarios(list(block))
                # map wrappee's local scenario_id -> lifted scenario_id at our level
                id_map: dict[str, str] = {}
                for ws in wrappee_scenarios:
                    block_enabled = {
                        s.step_idx for s in ws.steps if s.mask.is_all_enabled
                    }
                    lifted_enabled = block_enabled | background
                    lifted_sid = self._scenario_id(lifted_enabled)
                    id_map[ws.scenario_id] = lifted_sid
                    all_scenarios.append(
                        self._make_scenario(steps_tuple, lifted_enabled, lifted_sid)
                    )

                inner_meta_per_block[j] = {
                    "block": tuple(block),
                    "id_map": id_map,
                }

        # remember the structure for compute_shapley
        self._cache[steps_tuple] = {
            "groups": tuple(tuple(g) for g in groups),
            "outer_id_for_mask": outer_id_for_mask,
            "inner_meta_per_block": inner_meta_per_block,
        }

        # dedupe — outer and inner pools overlap on full/empty masks
        deduped: dict[str, ActionScenario] = {}
        for sc in all_scenarios:
            deduped.setdefault(sc.scenario_id, sc)

        return list(deduped.values())

    def compute_shapley(
        self,
        steps: list[int],
        scenario_values: dict[ScenarioId, float],
    ) -> torch.Tensor:
        steps_tuple = tuple(steps)
        entry = self._cache.get(steps_tuple)
        if entry is None:
            raise ValueError(
                f"compute_shapley called for steps={steps} without prior create_scenarios; "
                f"cached keys: {list(self._cache.keys())}"
            )

        groups: tuple[tuple[int, ...], ...] = entry["groups"]
        outer_id_for_mask: dict = entry["outer_id_for_mask"]
        inner_meta_per_block: dict = entry["inner_meta_per_block"]
        t = len(steps_tuple)
        k = len(groups)
        dtype = self._config.dtype
        if t == 0:
            return torch.zeros(0, dtype=dtype)

        # validate that all outer scenarios are present in the scores dict
        missing = [
            sid for sid in outer_id_for_mask.values() if sid not in scenario_values
        ]
        if missing:
            sample = missing[:3]
            raise ValueError(
                f"missing {len(missing)} outer scenario_value(s); examples: {sample}"
            )

        # block-level Shapley: each block is a single "player"
        outer_scores = {
            mask: float(scenario_values[sid])
            for mask, sid in outer_id_for_mask.items()
        }
        phi_block = self._exact_block_shapley(outer_scores, k, dtype)

        # distribute each phi_block to individual players via wrappee or uniform fallback
        phi = torch.zeros(t, dtype=dtype)
        idx_of = {s: i for i, s in enumerate(steps_tuple)}
        for j, block in enumerate(groups):
            # singleton block — player gets the block's phi as-is
            if len(block) == 1:
                phi[idx_of[block[0]]] = phi_block[j]
                continue

            meta = inner_meta_per_block.get(j)
            # no wrappee — split phi_block uniformly inside the block
            if meta is None or self._wrappee is None:
                share = phi_block[j] / len(block)
                for s in block:
                    phi[idx_of[s]] = share

                continue

            # ask wrappee for inner phi using lifted scenario values
            id_map: dict = meta["id_map"]
            wrappee_values = {
                ws_id: float(scenario_values[lifted_id])
                for ws_id, lifted_id in id_map.items()
            }
            phi_inner = self._wrappee.compute_shapley(list(block), wrappee_values)
            sum_inner = float(phi_inner.sum().item())
            # zero inner sum → fall back to uniform split (efficiency stays)
            if abs(sum_inner) < 1e-12:
                share = phi_block[j] / len(block)
                for s in block:
                    phi[idx_of[s]] = share

                continue

            # scale inner phi so that the block sum matches phi_block
            scale = phi_block[j] / sum_inner
            for local_idx, s in enumerate(block):
                phi[idx_of[s]] = float(phi_inner[local_idx]) * scale

        return phi

    @staticmethod
    def _exact_block_shapley(
        outer_scores: dict[tuple[bool, ...], float],
        k: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        phi = torch.zeros(k, dtype=dtype)
        if k == 0:
            return phi

        n_fact = factorial(k)
        all_blocks = tuple(range(k))
        for j in range(k):
            others = tuple(p for p in all_blocks if p != j)
            contribution = 0.0
            for size in range(k):
                weight = factorial(size) * factorial(k - size - 1) / n_fact
                for subset in combinations(others, size):
                    with_mask = AbstractShapleyComputor._build_outer_mask(
                        k, subset, j, included=True,
                    )
                    without_mask = AbstractShapleyComputor._build_outer_mask(
                        k, subset, j, included=False,
                    )
                    contribution += weight * (
                        outer_scores[with_mask] - outer_scores[without_mask]
                    )

            phi[j] = contribution

        return phi

    @staticmethod
    def _build_outer_mask(
        k: int,
        subset: tuple[int, ...],
        j: int,
        included: bool,
    ) -> tuple[bool, ...]:
        mask = [False] * k
        for s in subset:
            mask[s] = True

        if included:
            mask[j] = True

        return tuple(mask)

    @staticmethod
    def _enabled_from_mask(
        groups: list[list[int]],
        outer_mask: tuple[bool, ...],
    ) -> set[int]:
        enabled: set[int] = set()
        for j, included in enumerate(outer_mask):
            if included:
                enabled.update(groups[j])

        return enabled

    @staticmethod
    def _scenario_id(enabled: set[int] | frozenset[int]) -> str:
        # canonical id — sorted enabled step indices, unique across levels
        return "steps:" + ",".join(str(i) for i in sorted(enabled))

    @staticmethod
    def _make_scenario(
        all_steps: tuple[int, ...],
        enabled: set[int],
        scenario_id: str,
    ) -> ActionScenario:
        step_scenarios = tuple(
            StepActionScenario(
                step_idx=i,
                mask=(
                    ActionComponentMask.all_enabled()
                    if i in enabled
                    else ActionComponentMask.all_disabled()
                ),
            )
            for i in all_steps
        )
        return ActionScenario(
            scenario_id=scenario_id,
            query="",
            steps=step_scenarios,
        )


class ExactShapleyComputor(AbstractShapleyComputor):
    _config: ExactConfig

    def __init__(self, config: ExactConfig | None = None):
        super().__init__(config or ExactConfig())

    def _partition(self, steps: list[int]) -> list[list[int]]:
        # every player is its own group → outer Shapley reduces to classic exact Shapley
        return [[s] for s in steps]


class HierarchicalShapleyComputor(AbstractShapleyComputor):
    _config: HierarchicalConfig

    def __init__(self, config: HierarchicalConfig):
        if config.groups_per_level < 2:
            raise ValueError(
                f"HierarchicalConfig.groups_per_level must be >= 2, "
                f"got {config.groups_per_level}"
            )

        super().__init__(config)

    def _partition(self, steps: list[int]) -> list[list[int]]:
        k = self._config.groups_per_level
        n = len(steps)
        # small input — degenerate to singletons (becomes Exact)
        if n <= k:
            return [[s] for s in steps]

        # split into k contiguous chunks of (almost) equal size, order preserved
        base = n // k
        remainder = n % k
        groups: list[list[int]] = []
        idx = 0
        for j in range(k):
            size = base + (1 if j < remainder else 0)
            groups.append(list(steps[idx:idx + size]))
            idx += size

        return groups


class MonteCarloShapleyComputor(AbstractShapleyComputor):
    _config: MonteCarloConfig

    def __init__(self, config: MonteCarloConfig):
        if config.n_groups < 1:
            raise ValueError(
                f"MonteCarloConfig.n_groups must be >= 1, got {config.n_groups}"
            )

        super().__init__(config)

    def _partition(self, steps: list[int]) -> list[list[int]]:
        k = self._config.n_groups
        n = len(steps)
        if n <= k:
            return [[s] for s in steps]

        # shuffle, then cut at k-1 random positions → k non-empty groups of random sizes
        rng = random.Random(self._config.seed)
        shuffled = list(steps)
        rng.shuffle(shuffled)
        cuts = sorted(rng.sample(range(1, n), k - 1))
        groups: list[list[int]] = []
        prev = 0
        for c in cuts:
            groups.append(shuffled[prev:c])
            prev = c

        groups.append(shuffled[prev:])

        return groups