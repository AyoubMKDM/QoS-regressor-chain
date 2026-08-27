"""
svd_stage.py
============
Stage 1 of the pipeline: robust latent factorisation via the custom
FunkSVD model (L1 loss + L2 regularisation + bold-driver LR schedule),
stabilised with multi-start ("best of N") initialisation as described
in the paper.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from FunkSVD import FunkSVD


def train_funksvd_multi_start(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_valid: pd.DataFrame, y_valid: pd.Series,
    n_factors: int, learning_rate: float, reg_coeff: float,
    n_epochs: int, n_starts: int = 5, base_seed: int = 0,
    bias_strategy: str = "mean", stopping_rounds: int = 5,
    min_learning_rate: float = 1e-4, loss_function: str = "l1",
    regularization: str = "l2",
) -> Tuple[FunkSVD, float, List[float]]:
    """Train `n_starts` independently-seeded FunkSVD models on the same
    split and keep the one with the lowest validation MAE.

    Passing 
    - n_starts=1 reproduces the "without stabilisation" arm; 
    - n_starts=5 reproduces the "Best of 5" arm.

    Returns
    -------
    best_model : FunkSVD
    best_val_mae : float
    all_val_maes : list[float]  -- one entry per start, used for the
        multi-start stabilisation diagnostics.
    """
    best_model = None
    best_val_mae = float("inf")
    all_val_maes = []

    for k in range(n_starts):
        seed = base_seed * 1000 + k
        model = FunkSVD(
            learning_rate=learning_rate,
            n_factors=n_factors,
            reg_coeff=reg_coeff,
            min_learning_rate=min_learning_rate,
            loss_function=loss_function,
            regularization=regularization,
        )
        model.fit(
            X_train, y_train, n_epochs=n_epochs,
            X_valid=X_valid, y_valid=y_valid,
            stopping_rounds=stopping_rounds,
            verbose=0,
            bias_strategy=bias_strategy, random_seed=seed,
        )
        val_mae = float(model.calculate_val_mae(X_valid, y_valid))
        all_val_maes.append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model = model

    return best_model, best_val_mae, all_val_maes


def extract_latent_features_df(X_df: pd.DataFrame, svd_model: FunkSVD,
                                prefix: str, fallback_strategy: str = "mean"):
    """Map (user_id, service_id) rows to their dense [p_u || q_s] latent
    vectors, falling back to the mean/median embedding for IDs
    unseen during training."""
    u_idx = X_df["user_id"].map(svd_model.user_mapper).fillna(-1).astype(int).to_numpy()
    v_idx = X_df["service_id"].map(svd_model.service_mapper).fillna(-1).astype(int).to_numpy()

    if fallback_strategy == "mean":
        u_fallback = np.mean(svd_model.u_matrix, axis=0)
        v_fallback = np.mean(svd_model.v_matrix, axis=0)
    elif fallback_strategy == "median":
        u_fallback = np.median(svd_model.u_matrix, axis=0)
        v_fallback = np.median(svd_model.v_matrix, axis=0)
    else:
        raise ValueError("fallback_strategy must be 'mean' or 'median'")

    n, k = len(X_df), svd_model.n_factors
    u_vecs = np.zeros((n, k), dtype=np.float32)
    v_vecs = np.zeros((n, k), dtype=np.float32)

    known_u, known_v = u_idx >= 0, v_idx >= 0
    u_vecs[known_u] = svd_model.u_matrix[u_idx[known_u]].astype(np.float32)
    u_vecs[~known_u] = u_fallback.astype(np.float32)
    v_vecs[known_v] = svd_model.v_matrix[v_idx[known_v]].astype(np.float32)
    v_vecs[~known_v] = v_fallback.astype(np.float32)

    u_cols = [f"{prefix}_u_factor_{i}" for i in range(k)]
    v_cols = [f"{prefix}_v_factor_{i}" for i in range(k)]
    latent_df = pd.concat([
        pd.DataFrame(u_vecs, columns=u_cols, index=X_df.index),
        pd.DataFrame(v_vecs, columns=v_cols, index=X_df.index),
    ], axis=1)
    return latent_df, list(latent_df.columns)
