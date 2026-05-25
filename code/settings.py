CELL_FEATURE_DIM = 5
TEXT_FEATURE_DIM = 8

# phi penalty: penalty = COEF * max(scenario_scores) / log(T_think + LOG_OFFSET)
PHI_PENALTY_COEF = 0.2
PHI_PENALTY_LOG_OFFSET = 1

# actor-critic epochs per round = A + B / log(round_idx + 1), capped at MAX (round 0 → MAX)
AC_EPOCHS_FORMULA_A = 1
AC_EPOCHS_FORMULA_B = 4
AC_EPOCHS_MAX = 10