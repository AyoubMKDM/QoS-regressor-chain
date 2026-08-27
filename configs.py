"""
configs.py
==========
Fixed hyperparameters used to produce the paper's reported numbers.
"""

# ---- Stage 1: FunkSVD configs (paper Section 3.2, Table "Implementation Details") ----
SVD_RT_CFG = dict(n_epochs=150, n_factors=10, learning_rate=0.1, reg_coeff=0.13)
SVD_TP_CFG = dict(n_epochs=150, n_factors=5, learning_rate=0.1, reg_coeff=0.01)

# ---- Stage 2: LightGBM configs (best params from the paper's tuning) ----
_best_tp_params_raw = {
    "te_smoothing": 36.71388663714339,
    "learning_rate": 0.13429025334160893,
    "num_leaves": 189,
    "max_depth": 12,
    "min_child_samples": 75,
    "subsample": 0.9288986682184754,
    "colsample_bytree": 0.5333341611179487,
    "reg_alpha": 0.006380213383411606,
    "reg_lambda": 0.01746531562199221,
}
TP_TE_SMOOTHING = _best_tp_params_raw.pop("te_smoothing")
TP_LGBM_PARAMS = _best_tp_params_raw

_best_rt_params_raw = {
    "te_smoothing": 57.20041455125706,
    "learning_rate": 0.03574243547010367,
    "num_leaves": 58,
    "max_depth": 14,
    "min_child_samples": 77,
    "subsample": 0.9919725795788348,
    "colsample_bytree": 0.6376223683728611,
}
RT_TE_SMOOTHING = _best_rt_params_raw.pop("te_smoothing")
RT_LGBM_PARAMS = _best_rt_params_raw

# ---- Experiment grid (paper Section 4.2/4.3) ----
DENSITIES = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.15, 0.20]
SEEDS = list(range(10))
SVD_N_STARTS = 5  # "Best of 5" multi-start stabilisation (Section 3.2.3)
