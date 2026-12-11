# Shapley credit assignment for the Dreamer algorithm in terminal-reward tasks

Master's thesis project, Faculty of Mathematics, Physics and Informatics, Comenius University in Bratislava (Applied Informatics, 2026).

Author: Bc. Aleksandr Bukhtoiarov.
Supervisor: Mgr. Marek Šuppa.

## Project page (state on 2026-12-11)

### Current method

The agent solves the same task twice. The actions of the first attempt are replaced one by one by the actions of the second, in several random orders, and the world model of a Dreamer-style agent (RSSM) predicts the reward of every such combination. The averaged reward changes are Shapley-value estimates of each action's contribution; they correct the actor's training signal, while the reward and the critic stay unchanged.

### Progress

1. Logic puzzle (Knights and Knaves): binary answers were replaced, but all answers were chosen at once and independently, not step by step.
2. Arithmetic with memory: the contribution of memory writes was measured by omitting them; with two operations the success rate rose from 24 % to 52 % (one run, answers mod 10), with three or more operations there was no gain.
3. Information dependencies between actions: influence on later actions does not mean contribution to the reward, so actions are replaced instead of omitted.
4. Shapley values as a control variate in Dreamer: no significant gain (Modsum, 6 steps, 20 runs, p = 0.73).
5. Pair method (current): on Modsum with 8 steps, Shapley and fixed-order replacement reached at least 95 % in 9 of 10 runs, the other methods in none (exp47). With 30 further runs, the mean accuracy during training was 0.33 for two fixed orders, 0.40 for 4 random orders (same compute, p = 0.006) and 0.45 for 16 random orders (exp49).
6. 2026-12-11: pre-defense in Projektový seminár 2.

### Calendar and log

Dates come from the git history of this repository and from the dates of the run folders in `pilot/runs_server/`. The October rows come from the git history and dated notes of separate working folders that are not published here; they are outside the history of this repository. Periods without dated records are marked as such.

| Date | Work | Where |
|---|---|---|
| 2026-05-11 – 05-13 | Repository started; Projektový seminár 1 materials; notes on key papers | first commits, `docs/key_papers/` |
| 2026-05-19 – 05-25 | Project restarted with Shapley credit; Dreamer pipeline with a language model (Qwen, XGBLoRA) on arithmetic and TruthfulQA | `code/`, `notebooks/` |
| 2026-05-26 – 10-06 | No dated records | — |
| 2026-10-07 – 10-10 | Knights and Knaves with a language-model actor in a Dreamer-style agent: world model, pairwise value model with a language-model judge, Shapley credit over steps; comparison with SCAR; analysis of why step-level Shapley credit is biased | separate repository (not published here) |
| 2026-10-22 | Side experiment on credit assignment: Dreamer-style branching in a SAT solver; credit from the final outcome alone does not learn on search trees with hundreds of nodes, an advantage estimate does | separate folder (not published here) |
| 2026-10-23 – 11-28 | No dated records | — |
| 2026-11-29 – 12-02 | Memory-cells testbed: Shapley credit over cells, learned value without an oracle | `pilot/cells*`, `pilot/runs_server/cells*` |
| 2026-12-02 – 12-03 | Recursive Dreamer and arithmetic checks (experiments 12–24) | `pilot/runs_server/exp12*` – `exp24*` |
| 2026-12-03 – 12-04 | Knights and Knaves: replacing binary answers, grouped answers (experiment 25) | `pilot/runs_server/exp25*` |
| 2026-12-05 | Arithmetic with memory, omitting writes: two operations 24 % → 52 % (one run, answers mod 10; experiment 38) | `pilot/runs_server/exp38` |
| 2026-12-05 | Snapshot of the author's prototypes (cell Dreamer, RSSM with control variate, pair method); research report as of 2026-12-06 | `outer/261205/` |
| 2026-12-06 | RSSM Shapley on GPU: control variate without significant gain, pair method 9/10 runs solved, fixed vs random orders | `pilot/runs_server/exp44` – `exp49` |
| 2026-12-09 | Research chapter written and translated (en, sk), figures, results committed | `thesis/` |
| 2026-12-11 | Both abstracts, AIS assignment page, manual, this page; PS2 pre-defense | `ps2_predobhajoba_2026-12-11/`, `MANUAL.txt` |

Next steps: improve world-model learning so that Dreamer better understands the task and the consequences of its actions; the assignment also asks for a comparison with manual reward shaping and at least one text-based task, and for the effect of action segmentation.

### Materials

- Pre-defense: slides [`prezentacia.pptx`](ps2_predobhajoba_2026-12-11/prezentacia.pptx), preview [`nahlad.png`](ps2_predobhajoba_2026-12-11/nahlad.png), talk text [`text_vystupenia.txt`](ps2_predobhajoba_2026-12-11/text_vystupenia.txt).
- Thesis: English (language of the thesis) [`thesis/en/main.pdf`](thesis/en/main.pdf), Slovak [`thesis/sk/main.pdf`](thesis/sk/main.pdf); the written chapter is Research / Výskum ([`thesis/en/chapters/research.tex`](thesis/en/chapters/research.tex)).
- Source code: the author's prototypes [`outer/261205/x/`](outer/261205/x/) (`dreamer_shapley_cv.py`, `dreamer_shapley_pair.py`, earlier `cell_dreamer_*.py` and `previous_experiments/`); the version used for the reported runs [`pilot/rssm_shapley.py`](pilot/rssm_shapley.py); run lists [`pilot/exp47_jobs.py`](pilot/exp47_jobs.py), [`pilot/exp49_jobs.py`](pilot/exp49_jobs.py); statistics [`pilot/exp49_analyze.py`](pilot/exp49_analyze.py); figures [`docs/make_research_figures.py`](docs/make_research_figures.py).
- Libraries: Python 3.10+, PyTorch, NumPy, Matplotlib.
- Short manual (one page): [`MANUAL.txt`](MANUAL.txt).
- Results: logs with sample trajectories and summaries in [`pilot/runs_server/exp47/`](pilot/runs_server/exp47/SUMMARY.md) and [`pilot/runs_server/exp49/`](pilot/runs_server/exp49/RESULTS.md).
- Key papers: SCAR ([arXiv:2505.20417](https://arxiv.org/abs/2505.20417)), Dream to Control ([arXiv:1912.01603](https://arxiv.org/abs/1912.01603)), DreamerV3 ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)), The Shapley Value in Machine Learning ([arXiv:2202.05594](https://arxiv.org/abs/2202.05594)), Deep RL from Human Preferences ([arXiv:1706.03741](https://arxiv.org/abs/1706.03741)); notes in [`docs/key_papers/`](docs/key_papers/).

### Running

    python3 pilot/rssm_shapley.py --family pair --method shapley \
        --task modsum --H 8 --seed 10 --set pair_perms=16 > run.log

Other pair methods: `--method uniform|changed_uniform|order`; control-variate variants: `--family cv`. Self-tests run at the start; the last line `@@RESULT` holds the results in JSON. The exact parameters of every reported run are printed by `pilot/exp47_jobs.py` and `pilot/exp49_jobs.py`.

### Figures

![Pair method](thesis/images/research/pair_permutation.png)

![Experiment 1: methods on Modsum, 8 steps](thesis/images/research/modsum_h8_exp47.png)

![Experiment 2: fixed vs random orders](thesis/images/research/modsum_h8_exp49.png)

## Idea

In a reinforcement-learning episode with only a terminal reward, the agent receives one scalar at the end of a long sequence and no intermediate feedback. This thesis splits that terminal reward across the actions of the episode using Shapley values, with coalition values estimated by latent rollouts of a Dreamer-style world model. The world model already trained inside Dreamer plays the role of the coalition-value oracle, so no separate reward model and no extra environment interaction are needed. The per-action contributions are then used as a dense training signal for the policy and for the dynamics model.

## Layout

- `thesis/en/` — English version.
- `thesis/sk/` — Slovak version.
- `thesis/images/`, `thesis/references.bib` — shared assets.
- `code/` — Python package (`shapley_dreamer`), configs, scripts.
- `tests/` — unit tests.
- `notebooks/` — Colab notebooks.

## Building the thesis

From `thesis/en/` (or `thesis/sk/`):

    pdflatex main && bibtex main && pdflatex main && pdflatex main

## License

Not yet decided.
