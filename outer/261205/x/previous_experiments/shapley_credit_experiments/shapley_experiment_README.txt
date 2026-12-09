Exploratory CPU experiments; Python 3, PyTorch, NumPy.
This is a controlled adjacent-pair reduction environment (3 arithmetic operations), not full FIFO or Dreamer. The policy samples independent open-loop action heads. Correct intermediate steps are never supplied. Exact terminal reward (0/1), no modulo. The learned recurrent WM sees the actual states and terminal reward of sampled programs. Oracle experiments are diagnostic only.

Reproduce from the extracted directory:
python shapley_arithmetic_ablation.py --steps 1000 --seeds 0 1 2 3 4 --every 250
python shapley_world_model_ablation.py --steps 500 --seeds 0
python shapley_gradient_diagnostic.py --steps 500
python shapley_model_control_variate.py --steps 500 --seeds 0 1 2 --modes terminal loo shapley banzhaf

The last experiment uses 2 real programs per task; all methods run the same WM, and counterfactual programs beyond the 2 real endpoints are only predicted. The control variate adds a detached model-credit to the residual between real and model return, with a paired-sample residual baseline. Unbiasedness of the unregularized gradient holds for independent action heads and policy-sampled independent references conditional on the task, not arbitrary autoregressive Dreamer. LOO and Banzhaf are controls. Identical seed lists, real query budgets, fresh fixed holdout sets of 4000 expressions for actor results. No formal significance claim. CPU only.

shapley_arithmetic_results_all.json: 5-seed oracle comparison at equal 8 real terminal queries per task.
shapley_cv_all.json: 3-seed learned-WM control variate comparison (2 real terminal queries).
shapley_gradient_diagnostic.json: gradient mean squared error relative to exact enumeration, fixed uniform policy, 768 tasks, 64 reference pairs each.
shapley_wm_0*.json: auxiliary WM loss pilot, 1 seed.
shapley_interaction_results.json: attribution diagnostic on 20,000 randomly paired programs. Shapley allocations describe the chosen reference-dependent game, not ground-truth semantic correctness.
