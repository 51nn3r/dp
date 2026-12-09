# Chapter 1 (draft): Background

Working text: the sections, the claims each must make, the sources (keys of `thesis/references.bib`; entries still
missing from the .bib are marked [add]). Sources were read for `docs/literature.md`; items marked there as checked only
against the abstract must be read in full before they are cited for details.

## 1.1 Reinforcement learning with a terminal reward

- MDP, policy, return; episodic tasks where the reward is 0 until the last step (sutton2018).
- Credit assignment: which of the T decisions caused the outcome. With a terminal reward every decision of an episode
  receives the same return; the policy-gradient estimate sum_t R * grad log pi(a_t | s_t) has variance growing with T
  and with the number of decisions that do not matter.
- Baselines reduce variance without bias: a learned value (actor-critic), or the mean return of a group of samples for
  the same context (GRPO-style group baseline) [add: GRPO / DeepSeekMath]. The terminal-only regime of the thesis is
  this group-baseline policy gradient.
- PPO as the usual optimiser (ppo2017); not needed for the toy tasks, named for the LLM setting.

## 1.2 Classical answers to credit assignment

- Temporal difference and eligibility traces (sutton2018): spread credit back through a learned value; slow when the
  reward is far.
- Reward shaping: extra per-step rewards from a designer; potential-based shaping keeps the optimal policy
  [add: Ng et al. 1999]; other shaping can change it. The manual-shaping regime of the thesis uses the designer's
  per-decision correctness.
- Return decomposition: RUDDER (rudder2019) learns a return predictor and redistributes the return by its
  contribution analysis; hindsight credit assignment (hca2019) asks how likely an action was given the outcome.
- RLHF-specific dense rewards: process reward models [add: Math-Shepherd, PAV], token-level value models.

## 1.3 Shapley values

- Cooperative game (P players, worth v of every coalition, v(empty) = 0). Shapley value: the unique allocation that is
  efficient, symmetric, has null players at 0 and is additive.
- Formula over coalitions and the equivalent formula over orders (average marginal contribution over all P!
  orders).
- Estimation: exact for small P; Monte Carlo permutation sampling (strumbelj2014): M orders, P + 1 evaluations each,
  unbiased, efficiency holds per order; stratified / antithetic variants; Owen values for hierarchies of players
  (segments).
- Shapley in machine learning: feature attribution (shapleyml2022), data valuation; the cost (2^P or M(P+1)
  evaluations) and the choice of the "absent player" (what replaces a removed feature) as the two practical problems.
- Asymmetric / causal Shapley values [add: Frye et al. 2020; Heskes et al. 2020]: orders restricted by time; with one
  order the value of a step is its marginal gain, i.e. an advantage. Relevant because a trajectory has a time order.

## 1.4 Shapley credit for sequence generation

- SCAR (scar2025): players = tokens / spans / sentences of a generated text; worth = a preference reward model scoring
  the text with absent units blanked; dense reward R_t = KL + alpha * Shapley + (1 - alpha) * terminal; policy
  invariance for gamma = 1; gains over sparse, uniform and attention-based redistribution on IMDB, TL;DR, HH.
  Cost: token-level about 7x span-level. Needs a reward model that can score partial texts.
- Later work [add from literature.md]: Owen values over segments with GRPO advantages (OSPO); sequential Shapley over
  reasoning steps (SSVPO); multi-agent leave-one-out called Shapley (SHARP). A 2026 survey of credit assignment for
  LLM RL lists the Shapley family as the most expensive.

## 1.5 Counterfactual Shapley credit (phi-values)

- [add: Li, Lee, Bareinboim, RLC 2026] Players = actions of one episode; worth of a coalition = observed return minus
  the return when those actions are redrawn from a baseline policy (by default the agent's own) and the episode is
  replayed with the same exogenous noise. Same policy gradient in expectation; optimal policy unchanged.
- Needs a resettable simulator that can replay noise; the authors name learned world models as an open direction.
  This is the gap the thesis addresses: the counterfactual episodes are evaluated by a learned world model.

## 1.6 World models and Dreamer

- Model-based RL: learn the environment's dynamics and reward, plan or learn in the model.
- Dreamer (dreamer2020) and DreamerV3 (dreamerv3): recurrent state-space model (deterministic GRU state + stochastic
  latent), reward and continuation heads, actor and critic trained on imagined latent rollouts, lambda-returns.
- What the thesis uses: the world model as a cheap evaluator of trajectories that were never played (counterfactual
  rollouts), not as a planner. In tasks whose state does not change with the agent's decisions the world model reduces
  to a terminal-reward predictor of (context, decisions).

## 1.7 Target propagation (only for the scope section)

- Lee et al. 2015 [add]: every layer gets a target; the target is carried back by learned inverses (difference target
  propagation); with the exact Jacobian it is backpropagation. Meulemans et al. 2020, Ernoult et al. 2022 [add]:
  learned feedback to approximate backprop targets. Needed to place the cell system's carried-back edits.

## 1.8 Working memory of cells (the agent of the first pilot and of the register task)

- Agents that rewrite a small set of memory cells instead of growing a context; related: MemAct (memact2025),
  AgeMem (agemem2026). Kept short; motivation only.
