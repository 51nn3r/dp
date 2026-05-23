"""Manual demo of the Shapley Computor API.

Runs Exact, Hierarchical, and Monte-Carlo computors on a few toy games,
prints scenarios, V(S) scores, the resulting phi vector, and verifies the
efficiency property (sum(phi) == V(N) - V(empty)).

Usage:
    python scripts/demo_shapley_computor.py
"""
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from shapley import (  # noqa: E402
    ActionScenario,
    ExactShapleyComputor,
    HierarchicalConfig,
    HierarchicalShapleyComputor,
    MonteCarloConfig,
    MonteCarloShapleyComputor,
)
from shapley.computor import AbstractShapleyComputor  # noqa: E402


def coalition_of(scenario: ActionScenario) -> tuple[int, ...]:
    return tuple(s.step_idx for s in scenario.steps if s.mask.is_all_enabled)


def score_scenarios(
    scenarios: list[ActionScenario],
    value_fn: Callable[[tuple[int, ...]], float],
) -> dict[str, float]:
    return {sc.scenario_id: value_fn(coalition_of(sc)) for sc in scenarios}


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def run_demo(
    label: str,
    computor: AbstractShapleyComputor,
    steps: list[int],
    value_fn: Callable[[tuple[int, ...]], float],
) -> None:
    print_section(label)
    print(f"steps           = {steps}")
    print(f"computor        = {type(computor).__name__}")

    # let the computor produce all scenarios it needs
    scenarios = computor.create_scenarios(steps)
    print(f"scenarios       = {len(scenarios)} (full exact would be {2 ** len(steps)})")

    # mock executor: score every scenario via the provided value function
    scenario_values = score_scenarios(scenarios, value_fn)

    # show first few scenarios so the structure is visible
    print("\nfirst 8 scenarios:")
    for sc in scenarios[:8]:
        coalition = coalition_of(sc)
        print(f"  V({str(coalition):<18}) = {scenario_values[sc.scenario_id]:+.4f}    id={sc.scenario_id}")

    # compute_shapley returns the final phi vector
    phi = computor.compute_shapley(steps, scenario_values)
    print(f"\nphi             = {[f'{v:+.4f}' for v in phi.tolist()]}")

    # efficiency check
    v_full = value_fn(tuple(steps))
    v_empty = value_fn(())
    print(f"sum(phi)        = {phi.sum().item():+.6f}")
    print(f"V(N) - V(empty) = {v_full - v_empty:+.6f}")

    # release cached structure before the next run
    computor.clear_cache()


def main() -> None:
    # game 1: additive — phi[i] must equal coefficient[i]
    additive_coefs = [1.0, 2.5, -0.5, 3.0]

    def additive(c: tuple[int, ...]) -> float:
        return sum(additive_coefs[i] for i in c)

    # game 2: synergy — only {0, 1} together yield 1, otherwise 0
    def synergy(c: tuple[int, ...]) -> float:
        return 1.0 if 0 in c and 1 in c else 0.0

    # game 3: bigger additive — used to show recursion savings
    big_coefs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

    def big_additive(c: tuple[int, ...]) -> float:
        return sum(big_coefs[i] for i in c)

    # 1. Exact on a small additive game
    run_demo(
        "Exact computor — additive game (T=4)",
        ExactShapleyComputor(),
        steps=[0, 1, 2, 3],
        value_fn=additive,
    )

    # 2. Exact on synergy game (verifies symmetric split between players 0 and 1)
    run_demo(
        "Exact computor — synergy game (T=3)",
        ExactShapleyComputor(),
        steps=[0, 1, 2],
        value_fn=synergy,
    )

    # 3. Hierarchical(Exact) — still recovers additive coefficients exactly
    run_demo(
        "Hierarchical(Exact, groups=2) — additive (T=4)",
        HierarchicalShapleyComputor(
            HierarchicalConfig(groups_per_level=2, wrappee=ExactShapleyComputor()),
        ),
        steps=[0, 1, 2, 3],
        value_fn=additive,
    )

    # 4. Two-level recursive Hierarchical — shows scenario savings vs full exact
    run_demo(
        "Hierarchical(Hierarchical(Exact)) — additive (T=8)",
        HierarchicalShapleyComputor(
            HierarchicalConfig(
                groups_per_level=2,
                wrappee=HierarchicalShapleyComputor(
                    HierarchicalConfig(
                        groups_per_level=2,
                        wrappee=ExactShapleyComputor(),
                    ),
                ),
            ),
        ),
        steps=list(range(8)),
        value_fn=big_additive,
    )

    # 5. Hierarchical without wrappee — self-inits to itself, recursion deepens automatically
    run_demo(
        "Hierarchical(no wrappee → self-init) — additive (T=4)",
        HierarchicalShapleyComputor(HierarchicalConfig(groups_per_level=2)),
        steps=[0, 1, 2, 3],
        value_fn=additive,
    )

    # 6. Monte-Carlo grouping with Exact inner — also recovers additive coefficients
    run_demo(
        "MonteCarlo(Exact, n_groups=2, seed=42) — additive (T=4)",
        MonteCarloShapleyComputor(
            MonteCarloConfig(n_groups=2, seed=42, wrappee=ExactShapleyComputor()),
        ),
        steps=[0, 1, 2, 3],
        value_fn=additive,
    )

    # 7. MC without wrappee — self-inits to itself, random partitioning all the way down
    run_demo(
        "MonteCarlo(no wrappee → self-init) — additive (T=4)",
        MonteCarloShapleyComputor(MonteCarloConfig(n_groups=2, seed=7)),
        steps=[0, 1, 2, 3],
        value_fn=additive,
    )

    # 8. Combined MC outer + Hierarchical inner on T=8 — biggest scenario savings
    run_demo(
        "MonteCarlo(Hierarchical(Exact)) — additive (T=8)",
        MonteCarloShapleyComputor(
            MonteCarloConfig(
                n_groups=2,
                seed=42,
                wrappee=HierarchicalShapleyComputor(
                    HierarchicalConfig(
                        groups_per_level=2,
                        wrappee=ExactShapleyComputor(),
                    ),
                ),
            ),
        ),
        steps=list(range(8)),
        value_fn=big_additive,
    )


if __name__ == "__main__":
    main()