CELL_FEATURE_DIM = 5
TEXT_FEATURE_DIM = 8

# phi penalty: penalty = COEF * max(scenario_scores) / log(T_think + LOG_OFFSET)
PHI_PENALTY_COEF = 0.2
PHI_PENALTY_LOG_OFFSET = 1

# WM and AC epochs per round share a warmup schedule:
#   epochs(n) = clamp(round(A + B / log(n+1)), 1, MAX); round 0 → MAX
# LLM phase keeps the fixed value from CONFIG (no schedule).
PHASE_EPOCHS_FORMULA_A = 1
PHASE_EPOCHS_FORMULA_B = 4
PHASE_EPOCHS_MAX = 5