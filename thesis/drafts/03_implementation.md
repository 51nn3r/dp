# Chapter 3 (draft): Implementation

Working text: what exists, where, and how it is checked. Paths are relative to the repository root.

## 3.1 Overview

Two layers of code:
1. `code/` - the Python package of the first pipeline (frozen LLM agent writing to cells, Dreamer-style world model,
   Shapley targets), with unit and integration tests in `tests/` (16 test modules). It is the code of the PS1 pilot.
2. `pilot/` - small, self-contained experiment scripts (one file per experiment family, PyTorch only) that produced the
   results of Chapter 4, and their job lists for the GPU runner.

## 3.2 Shapley estimators (`code/shapley/computor.py`)

- `ExactShapleyComputor`: all coalitions; reference for small P.
- `MonteCarloShapleyComputor`: permutation sampling, M orders, cost M * (P + 1) worth evaluations.
- `HierarchicalShapleyComputor`: players grouped into segments (Owen-style two-level game).
- Common contract (`AbstractShapleyComputor`): a worth function over coalitions (batched), returns phi per player.
- Tests: NOT in `tests/` at the moment (the ROADMAP says the estimators were checked against the axioms in the May
  pipeline; those tests are not in the current tree). To write: efficiency, symmetry, null player, additivity on games
  with known values; Monte Carlo converging to the exact values.

## 3.3 Experiment scripts used in Chapter 4 (`pilot/`)

| script | what | key parts |
|---|---|---|
| `cells_kk.py` | K&K generator (unique-solution puzzles, checked against brute force: 800/800), the cell system and the transformer reference | `puzzles()`, `Embed`, `Readout` |
| `cells_kk_rl.py` | K&K with a terminal reward: the three regimes and the controls | `WorldModel`, `wm_prob()` (batched, chunked), `shapley_flips()` (M orders, players = segments, all coalitions of all orders in one batch) |
| `cells_tp.py` | the register task (S3 products) on the cell system | `shapley_edits()` (Shapley acceptance of carried-back edits by real forward recomputation) |
| `cells_cifar.py`, `cells_drv.py` | scope experiments (supervised CIFAR-10; drivers) | |

`shapley_flips` evaluates, for every episode in the batch, M random orders of P players; for each order the P + 1
prefixes are turned into flip masks and scored by the world model in one batched call (B * M * (P + 1) answers), the
gains along each order are scattered back to the players and averaged. Efficiency (gains add up to
v(all) - v(empty)) holds per order by construction and was checked numerically.

## 3.4 Running the experiments: the sandboxed GPU runner

The experiments ran on a shared server with two RTX 4090 cards. Jobs were started through a small runner written for
this work: a restricted SSH key that only accepts a fixed set of commands (status, submit, logs, stop), a scheduler that
starts a job only on a card without other users' processes, and a sandbox per job (no network, no writes to disk,
reads only the code and allowed data folders, no child processes; bubblewrap + Landlock + seccomp). Results are the
last line of a job's log (`@@RESULT {json}`), streamed back to the local machine. Each experiment is a list of jobs
(`pilot/runs/expNN_jobs.json`) with the exact command-line arguments, so every number in Chapter 4 can be re-run from
the job list and the script version.

## 3.5 Reproducibility

- Seeds: every run fixes the seed of PyTorch and of the data generator; test sets use a separate fixed seed.
- Every result file stores the full configuration (`config`), the learning curve and peak GPU memory.
- `docs/make_ps2_figures.py` reads the result files and draws the figures of Chapter 4.

## 3.6 To do

- Move the Shapley parts of `cells_kk_rl.py` and `cells_tp.py` onto `code/shapley` (one implementation), with tests
  for `shapley_flips` against `ExactShapleyComputor` on small P.
- Tests for the puzzle generator (uniqueness) and for the world-model batching.
