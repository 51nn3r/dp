# PS2 talk (English): what to say on each slide

Generated from the speaker notes of `slides.en.md`; about 11-13 minutes at a calm pace.

## 1. Shapley credit assignment for Dreamer in terminal-reward tasks

Good afternoon. At the first seminar I showed the idea and a first pilot. Today: what the method is exactly, two controlled experiments with several seeds, what works, what does not, and the plan to the final thesis.

## 2. Recap: one reward at the end

The setting has not changed. An episode is a sequence of discrete decisions and the only feedback is one number at the end. Every decision gets the same signal, so the gradient is noisy and grows noisier with the number of decisions.

## 3. Method in one slide

Decisions are players of a cooperative game. A coalition is a set of decisions replaced by a baseline; for yes-no decisions the baseline is the other answer. The worth of a coalition is the reward the world model predicts for the modified trajectory. The world model is trained only on the agent's own trajectories and rewards. Shapley values are estimated by permutation sampling: M random orders, each costs P plus one evaluations of the world model. The credit of a decision is minus the Shapley value of replacing it.

## 4. Since PS1

The pilot at PS1 was one seed and both curves later collapsed, so I stopped relying on it. Instead I built two small controlled tasks where the right answer is known exactly, so that every regime can be compared fairly and repeated with several seeds.

## 5. Task 1: Knights and Knaves, terminal reward only

Knights and knaves: the agent must label every person. The environment checks only the whole answer. The world model sees the same puzzles and the agent's answers with their rewards, nothing else.

## 6. Three regimes (as in the abstract) and two controls

All regimes share everything except the credit. Terminal only is the group baseline of GRPO. Manual shaping even gets the true correctness of every person. The two controls separate what the world model gives by itself from what the Shapley decomposition adds.

## 7. Result: Shapley with pairs wins in every seed

Each dot is a seed, the bar is the mean. Shapley with pairs of decisions as players: 0.85 on average and better than terminal-only in all five seeds; it also reaches 0.75 in every seed, while terminal only and shaping never do. Manual shaping does not help at all: a locally correct answer about one person can still belong to a wrong assignment. The world model as a plain critic already helps, 0.71, but unstably; the decomposition adds on top of it.

## 8. Ablation: segmentation (who is a player)

Segmentation decides whether the credit works. Single decisions as players give nothing over terminal-only credit, although the sign of their credit is right about as often as with pairs, so the reason is still open; pairs work in every seed; coarser players work on average but fail in one seed. I also have to be honest about the limit: with four or five people every regime stays low, a terminal reward on the whole answer is a weak signal there.

## 9. Ablation: number of sampled orders M (pairs)

The second ablation of the abstract: the number of sampled orders. With pairs as players, even two orders beat terminal-only credit in every seed. Sixteen orders are the best and the steadiest, but with five seeds the difference to eight is not significant. Cost grows linearly with M, so in practice a small M with good segmentation is the sensible choice.

## 10. Task 2: accept or reject your own edits

The same game has a second use. A learner proposes changes to its earlier steps; applying all of them fails in every run. If each step keeps its edit only when its Shapley value, measured by real recomputation, is positive, five of eight runs solve the task. Again, more orders are not better: sixteen orders work worse than four.

## 11. Where the method stops

Four boundaries. Shapley redistributes a signal; it cannot create one. With larger puzzles all regimes are weak. On this task a different update rule, which uses the credit as a target, gives more than a better credit: there even the terminal reward alone reaches 1.00 at two people. And when I tried to use the same carried-back edits instead of backpropagation on supervised tasks, it turned out to be target propagation: equal to backprop with exact derivatives and worse without them. So the method belongs where gradients do not exist.

## 12. Implementation

The estimators are in the package; the experiments are small scripts. Every coalition of every sampled order is evaluated by the world model in one batched call. The runs used a shared server with two GPUs through a sandboxed runner I wrote for this, so every number can be re-run from its job list.

## 13. Plan to the final thesis

Next steps. First, how often the credit has the right sign, and more seeds for the controls. Then the closest recent work, counterfactual Shapley credit, which needs a simulator that replays noise: the world model can play that role, and that is the gap I want to close. Then a task with dynamics, and module calls, where an agent calls a solver and has to learn what to ask without any gradient.

## 14. Key papers and a question

These are the three papers the thesis builds on. My question is about the second: its guarantee holds with a perfect simulator; with a learned world model the credit is biased by the model's error, and I would like to know how much error the guarantee tolerates.

## 15. Summary

To sum up: the proposed credit works on the controlled task and is robust across seeds when the players are pairs of decisions; the same game also filters a learner's own edits; and I know where it stops. Thank you.
