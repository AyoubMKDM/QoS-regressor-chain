"""
configs.py
==========
Fixed hyperparameters used to produce the paper's reported numbers.
"""

# ---- Stage 1: FunkSVD configs (paper Section 3.2, Table "Implementation Details") ----
SVD_RT_CFG = dict(n_epochs=150, n_factors=10, learning_rate=0.1, reg_coeff=0.13)
SVD_TP_CFG = dict(n_epochs=150, n_factors=5, learning_rate=0.1, reg_coeff=0.01)

# ---- Stage 2: LightGBM configs (best params from the paper's tuning) ----
TP_TE_SMOOTHING = 22.9218
TP_LGBM_PARAMS = {
    "learning_rate": 0.0292,
    "num_leaves": 245,
    "max_depth": 14,
    "min_child_samples": 29,
    "subsample": 0.7162,
    "subsample_freq": 1,
    "colsample_bytree": 0.9984,
    "reg_alpha": 0.0,
    "reg_lambda": 3.283438
}

_best_rt_params_raw = {'learning_rate': 0.010055644433243967, 'num_leaves': 234, 'max_depth': 16, 'min_child_samples': 48, 'subsample': 0.9417265760411387, 'colsample_bytree': 0.8054413179640836, 'reg_alpha': 6.154357583585018e-05, 'reg_lambda': 0.014322561387572982, 'te_smoothing': 50.72593419026379}
RT_TE_SMOOTHING = _best_rt_params_raw.pop("te_smoothing")
RT_LGBM_PARAMS = _best_rt_params_raw

# ---- Experiment grid (paper Section 4.2/4.3) ----
DENSITIES = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.15, 0.20]
SEEDS = list(range(10))
SVD_N_STARTS = 5  # "Best of 5" multi-start stabilisation (Section 3.2.3)
