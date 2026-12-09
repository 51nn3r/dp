# Chapter 2 (draft): Proposed method

Working text. Notation follows the background chapter. Where the experiments fixed a choice, the value used is given.

## 2.1 Setting

An episode is a sequence of discrete decisions a = (a_1, ..., a_N) made by a policy pi_theta for a context x (a
puzzle, a prompt, a task description). The environment returns one scalar at the end, R(x, a) (in the experiments
R in {0, 1}: the whole answer is right or not). No intermediate reward exists. The aim is a dense signal c_i, one
number per decision, that tells the policy which decisions helped and which hurt, without new interaction with the
environment and without hand-made per-step rewards.

## 2.2 The trajectory as a cooperative game

Players are the decisions (or segments of decisions, 2.5). A coalition S is a set of players whose decisions are
replaced by a baseline decision; in the experiments the decisions are binary and the baseline of a_i is its
alternative 1 - a_i (a "flip"). The worth of a coalition is the expected terminal reward of the modified trajectory:

    v(S) = E[R(x, a^S)],   a^S_i = baseline(a_i) if i in S, a_i otherwise.

The Shapley value of player i,

    phi_i = sum over S not containing i of |S|! (P - |S| - 1)! / P! * (v(S + {i}) - v(S)),

is the average gain of replacing i over all orders in which the players can be replaced. The credit of decision i is
c_i = -phi_i: replacing a good decision lowers the worth (phi_i < 0, credit > 0), replacing a bad one raises it.

Why Shapley and not one replacement at a time (the "leave-one-out" credit v({i}) - v({})): when two decisions are
both wrong, replacing one alone may not change the outcome; only replacing both does. Leave-one-out gives both zero;
Shapley splits the joint gain between them (efficiency: sum_i phi_i = v(all) - v({})). The experiments include
leave-one-out as a control (2.6).

## 2.3 The world model as the coalition-value oracle

The worth v(S) needs R for trajectories that were never played. SCAR obtains it from a reward model trained on human
preferences; counterfactual Shapley credit (phi-values) obtains it by replaying a resettable simulator. Here it comes
from the agent's own world model, as in Dreamer: a network q_psi(x, a) trained on the agent's real experience to
predict the terminal reward,

    L_wm(psi) = BCE(q_psi(x, a), R(x, a))   on the trajectories the agent actually played,

and queried on the counterfactual trajectories, v(S) ~ q_psi(x, a^S). In Dreamer the world model predicts the next
latent state and the reward and the policy learns in imagined rollouts. In the tasks of this thesis the environment's
state does not change with the decisions (the puzzle stays the same), so a rollout of the modified trajectory reduces
to one evaluation of the reward predictor on (x, a^S). The method does not depend on this: for environments with
dynamics the same v(S) is estimated by a latent rollout of the modified action sequence.

What the world model sees and learns from: only the agent's own trajectories and terminal rewards (no labels of
individual decisions). In the experiments: a 3-layer transformer encoder (width 64) over the puzzle text with the
answer embedded at each person's name cell, trained online, one step per update, on the same batch the policy is
trained on.

## 2.4 Estimating the Shapley values

Exact Shapley values need v on 2^P coalitions. Permutation sampling (Strumbelj and Kononenko) draws M random orders of
the players; along each order the players are added one at a time and each gets the gain it causes:

    phi_i ~ (1/M) * sum over orders o of [v(pre_o(i) + {i}) - v(pre_o(i))].

One order costs P + 1 evaluations of the world model (the prefixes of the order), so the cost is M * (P + 1) world-model
calls per episode, done in one batch. The estimate keeps efficiency exactly for every order: the gains along an order
add up to v(all) - v({}) (checked numerically in the experiments).

## 2.5 Segmentation: what a player is

A player may be one decision or a segment of consecutive decisions (in K&K: the answers about seg consecutive people).
All decisions of a segment share the segment's credit. Coarser players have fewer coalitions (cheaper, less variance
of the estimate); finer players say more about which decision is wrong. Which effect wins is an empirical question
(Chapter 4: pairs work, single decisions do not, although their credit's sign is right as often). Segment size is one of the two ablations the abstract promises (the other is M).

## 2.6 Using the credit: the three regimes and the controls

All regimes share the same policy, exploration (each decision random with chance 0.2), entropy bonus (0.01), group of
G = 4 answers sampled per context, and update rule (policy gradient on the per-decision credit):

    L_pi(theta) = - sum_i c_i log pi_theta(a_i | x) - 0.01 * H(pi_theta(. | x)).

| regime | credit c_i of decision i |
|---|---|
| terminal only | R(x, a) - mean of R over the G answers to the same x, the same for every decision (GRPO-style group baseline) |
| manual shaping | 1 if decision i itself is right (designer's per-decision reward) minus its group mean |
| Shapley (proposed) | -phi_i from the world model, players = segments of seg decisions, M orders |
| control: world model as critic | q_psi(x, a) - group mean, the same for every decision (a learned critic, no counterfactuals) |
| control: one change at a time | q_psi(x, a) - q_psi(x, a with decision i flipped) (leave-one-out) |

The controls separate what the world model gives by itself (a better-calibrated outcome than the 0/1 reward) from what
the counterfactual decomposition adds.

A second update rule was tested: the counterfactual is accepted as a target (decision i is pushed towards its flip
when c_i < 0 and towards itself when c_i > 0, weighted by |c_i|, by the log-likelihood). It reaches the same plateau
with every credit, so the comparisons use the policy gradient.

## 2.7 Shapley acceptance of edits (the cell system)

The same game also decides which of a learner's own proposed changes to keep. In the author's cell system, one expert
rewrites a working memory of cells step after step; from the error at the end a wanted change of the final cells is
computed and carried back to earlier steps, giving a proposed edit e_t for every step t. Applying all edits can hurt
(edits carried far back are inaccurate). The edits are therefore players: a coalition applies its edits during a real
forward recomputation of the steps, the worth is the negative final loss, and each step learns its edit only if the
edit's Shapley value is positive ("accept or dispute"). Players can again be single steps or segments of steps.

## 2.8 Cost

Per episode: M * (P + 1) evaluations of the world model, batched (P players). With P = N / seg this is the main knob:
pairs halve the cost of per-decision players. The world model is small next to the policy in the experiments, so the
overhead was a factor of about 2 to 4 in wall time (exp25: about 760 s terminal only vs 1700-2800 s Shapley for 30000
updates, same GPU).

## 2.9 Relation to existing methods (to be cross-referenced from Background)

- SCAR: same game over tokens or spans, worth from a preference reward model with absent units blanked; here the
  worth comes from the agent's own world model and absent decisions are replaced by a baseline decision.
- Counterfactual Shapley credit (phi-values): absent decisions are redrawn from the policy and the episode is
  replayed with the same noise in a simulator; this thesis replaces the simulator by a learned world model (the gap
  noted in that work). The baseline "flip" used here is the simplest choice for binary decisions; redrawing from the
  policy (self-baseline) is a planned variant.
- Group baselines (GRPO): the terminal-only regime of this thesis is exactly a group-baseline policy gradient.
- Reward shaping: the manual-shaping regime uses ground-truth per-decision correctness, i.e. information the
  proposed method does not get.
