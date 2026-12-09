---
marp: true
theme: default
size: 16:9
paginate: true
footer: 'Aleksandr Bukhtoiarov, Comenius University, FMFI UK, Master program in Applied Informatics'
style: |
  section {
    font-family: 'DejaVu Sans', 'Segoe UI', sans-serif;
    padding: 60px 70px;
    color: #222;
  }
  h1 {
    font-size: 1.5em;
    margin-bottom: 0.5em;
    color: #222;
  }
  h2 {
    font-size: 1.1em;
    color: #4477AA;
    margin-top: 0.3em;
  }
  footer {
    font-size: 0.55em;
    color: #4477AA;
    font-weight: 600;
    left: 0;
    right: 0;
    width: 100%;
    text-align: center;
  }
  section::after {
    font-size: 0.55em;
    color: #888;
  }
  img {
    display: block;
    margin: 0 auto;
  }
  ul, ol {
    font-size: 0.95em;
  }
  strong {
    color: #4477AA;
  }
  .columns {
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 2rem;
    align-items: center;
  }
  table {
    font-size: 0.72em;
    margin: 0 auto;
  }
---

<!-- _paginate: false -->
<!-- _footer: '' -->

# Shapley credit assignment for Dreamer<br>in terminal-reward tasks

<br>

**Bc. Aleksandr Bukhtoiarov**
Supervisor: **Mgr. Marek Šuppa**

Comenius University in Bratislava — FMFI
Master program in Applied Informatics

Projektový seminár 2 · 11.12.2026

<!--
Speaker: Good afternoon. At the first seminar I showed the idea and a first pilot. Today: what the method is exactly, two controlled experiments with several seeds, what works, what does not, and the plan to the final thesis.
-->

---

# Recap: one reward at the end

![w:950](../../thesis/images/slides/slide_03_terminal_reward.png)

- The agent makes N discrete decisions; the environment says only *right / wrong* at the end
- Question of the thesis: which decisions deserve the credit?

<!--
Speaker: The setting has not changed. An episode is a sequence of discrete decisions and the only feedback is one number at the end. Every decision gets the same signal, so the gradient is noisy and grows noisier with the number of decisions.
-->

---

# Method in one slide

<div class="columns">
<div>

![w:620](../../thesis/images/slides/slide_04_shapley_split.png)

</div>
<div>

- **Players**: decisions (or segments of decisions)
- **Coalition S**: these decisions replaced by a baseline (here: flipped)
- **Worth v(S)**: the agent's **world model** predicts the reward of the modified trajectory
- **Credit**: −φᵢ, Shapley value by M random orders, cost M·(P+1) model calls

</div>
</div>

<!--
Speaker: Decisions are players of a cooperative game. A coalition is a set of decisions replaced by a baseline; for yes-no decisions the baseline is the other answer. The worth of a coalition is the reward the world model predicts for the modified trajectory. The world model is trained only on the agent's own trajectories and rewards. Shapley values are estimated by permutation sampling: M random orders, each costs P plus one evaluations of the world model. The credit of a decision is minus the Shapley value of replacing it.
-->

---

# Since PS1

| PS1 (May) | now |
|---|---|
| frozen LLM, arithmetic, 1 seed | small models, tasks with exactly known answers |
| Shapley 0.30 vs 0.13, both curves collapse | 5 seeds per main arm, tests of significance |
| one regime vs another | the abstract's three regimes + controls + ablations (M, segmentation) |
| | second use of the game: accept or reject a learner's own edits |

<!--
Speaker: The pilot at PS1 was one seed and both curves later collapsed, so I stopped relying on it. Instead I built two small controlled tasks where the right answer is known exactly, so that every regime can be compared fairly and repeated with several seeds.
-->

---

# Task 1: Knights and Knaves, terminal reward only

- N people, each says one statement about one or two people; knights tell the truth, knaves lie
- exactly one consistent assignment (checked by brute force); train 2–5 people, test 2–8
- agent: transformer, 203k parameters, one decision per person
- reward: **1 if the whole answer is right, else 0** — nothing per person
- world model: small transformer, puzzle + answer → P(right), learns from the agent's own answers

<!--
Speaker: Knights and knaves: the agent must label every person. The environment checks only the whole answer. The world model sees the same puzzles and the agent's answers with their rewards, nothing else.
-->

---

# Three regimes (as in the abstract) and two controls

| credit of a decision | regime |
|---|---|
| reward − mean of 4 answers to the same puzzle | **terminal only** (GRPO-style) |
| 1 if this person's answer is right − group mean | **manual shaping** |
| −φ from the world model, players = segments | **Shapley (proposed)** |
| world model's P(right) − group mean, same for all | control: critic, no counterfactuals |
| P(right) − P(right with this decision flipped) | control: one change at a time |

Same policy, exploration, entropy bonus and update for all.

<!--
Speaker: All regimes share everything except the credit. Terminal only is the group baseline of GRPO. Manual shaping even gets the true correctness of every person. The two controls separate what the world model gives by itself from what the Shapley decomposition adds.
-->

---

# Result: Shapley with pairs wins in every seed

![w:1050](../../thesis/images/ps2/kk_terminal_credit.png)

Pairs **0.85** vs terminal only **0.53** vs shaping **0.50** (2 people, 5 seeds; Mann–Whitney p = 0.004); pairs reach 0.75 in 5/5 seeds (median 13k updates), terminal only and shaping in 0

<!--
Speaker: Each dot is a seed, the bar is the mean. Shapley with pairs of decisions as players: 0.85 on average and better than terminal-only in all five seeds; it also reaches 0.75 in every seed, while terminal only and shaping never do. Manual shaping does not help at all: a locally correct answer about one person can still belong to a wrong assignment. The world model as a plain critic already helps, 0.71, but unstably; the decomposition adds on top of it.
-->

---

# Ablation: segmentation (who is a player)

<div class="columns">
<div>

![w:650](../../thesis/images/ps2/kk_segmentation.png)

</div>
<div>

- single decisions = no better than terminal only
- **pairs: good in every seed**
- groups of 3 / whole answer: same mean, fail in 1 of 5 seeds
- at 4–5 people all regimes stay low (0.13–0.22)

</div>
</div>

<!--
Speaker: Segmentation decides whether the credit works. Single decisions as players give nothing over terminal-only credit, although the sign of their credit is right about as often as with pairs, so the reason is still open; pairs work in every seed; coarser players work on average but fail in one seed. I also have to be honest about the limit: with four or five people every regime stays low, a terminal reward on the whole answer is a weak signal there.
-->

---

# Ablation: number of sampled orders M (pairs)

![w:820](../../thesis/images/ps2/kk_orders_M.png)

Every M beats terminal only in **every seed**; M = 16 best (0.91), not significantly above M = 8 (p = 0.075); cost grows linearly with M

<!--
Speaker: The second ablation of the abstract: the number of sampled orders. With pairs as players, even two orders beat terminal-only credit in every seed. Sixteen orders are the best and the steadiest, but with five seeds the difference to eight is not significant. Cost grows linearly with M, so in practice a small M with good segmentation is the sensible choice.
-->

---

# Task 2: accept or reject your own edits

![w:850](../../thesis/images/ps2/registers_acceptance.png)

Cell system on products in S3; edits carried back from the final error; a step keeps its edit **only if its Shapley value is positive**: 5/8 vs 0/8 runs (Fisher p = 0.013)

<!--
Speaker: The same game has a second use. A learner proposes changes to its earlier steps; applying all of them fails in every run. If each step keeps its edit only when its Shapley value, measured by real recomputation, is positive, five of eight runs solve the task. Again, more orders are not better: sixteen orders work worse than four.
-->

---

# Where the method stops

- **No signal, nothing to split**: long products with a final label only — nothing learns, gradient descent included
- **Large puzzles**: all regimes 0.13–0.21 at 5 people
- **The update rule matters more here**: with the credit used as a target instead of a policy gradient, even terminal-only reaches 1.00 at 2 people, and the credit makes no difference
- **Not a replacement for backpropagation**: carrying edits back on supervised tasks = target propagation; with exact derivatives identical to backprop, without them worse (CIFAR-10 0.58 vs 0.83)
- Its place: **no gradient exists** — terminal rewards, non-differentiable steps (sign writes: 3/3 vs straight-through 0/3)

<!--
Speaker: Four boundaries. Shapley redistributes a signal; it cannot create one. With larger puzzles all regimes are weak. On this task a different update rule, which uses the credit as a target, gives more than a better credit: there even the terminal reward alone reaches 1.00 at two people. And when I tried to use the same carried-back edits instead of backpropagation on supervised tasks, it turned out to be target propagation: equal to backprop with exact derivatives and worse without them. So the method belongs where gradients do not exist.
-->

---

# Implementation

- `code/shapley`: exact, Monte Carlo and hierarchical estimators
- `pilot/`: one script per experiment; Shapley over all orders of a batch in **one** world-model call
- shared GPU server, sandboxed runner: restricted key, no network, no disk writes, only free cards
- every result stores its full configuration and curve; figures are drawn from result files

<!--
Speaker: The estimators are in the package; the experiments are small scripts. Every coalition of every sampled order is evaluated by the world model in one batched call. The runs used a shared server with two GPUs through a sandboxed runner I wrote for this, so every number can be re-run from its job list.
-->

---

# Plan to the final thesis

1. Share of credits with the right sign; more seeds for the controls
2. Self-baseline (redraw from the policy) and same-noise replay in the world model — φ-values (Li et al. 2026) without a simulator
3. A task with dynamics, where the world model rolls forward
4. Module calls: experts that are programs (SAT solver, calculator) — the questions to them are discrete, credit must be counterfactual
5. Chapters: Background complete first; Method, Experiments from the drafts

<!--
Speaker: Next steps. First, how often the credit has the right sign, and more seeds for the controls. Then the closest recent work, counterfactual Shapley credit, which needs a simulator that replays noise: the world model can play that role, and that is the gap I want to close. Then a task with dynamics, and module calls, where an agent calls a solver and has to learn what to ask without any gradient.
-->

---

# Key papers and a question

- **SCAR** (Cao et al. 2025): Shapley over tokens / spans, worth from a reward model
- **Counterfactual Shapley credit** (Li, Lee, Bareinboim, RLC 2026): actions redrawn from the policy, same-noise replay, unchanged optimal policy — needs a simulator
- **DreamerV3** (Hafner et al.): world model + learning in imagination

**Question:** can a learned world model replace the simulator in φ-values without breaking the unchanged-optimal-policy guarantee — how large may the model's error be?

<!--
Speaker: These are the three papers the thesis builds on. My question is about the second: its guarantee holds with a perfect simulator; with a learned world model the credit is biased by the model's error, and I would like to know how much error the guarantee tolerates.
-->

---

# Summary

- Shapley credit from the agent's own world model beats terminal-only credit and manual shaping (0.85 vs 0.53 vs 0.50, every seed)
- **Segmentation is the key knob**; the number of orders M only fine-tunes it (M = 16: 0.91)
- The same game accepts or rejects a learner's own edits (5/8 vs 0/8)
- Boundaries are known: no signal, large puzzles, not a substitute for backprop

<br>

## Thank you

<!--
Speaker: To sum up: the proposed credit works on the controlled task and is robust across seeds when the players are pairs of decisions; the same game also filters a learner's own edits; and I know where it stops. Thank you.
-->
