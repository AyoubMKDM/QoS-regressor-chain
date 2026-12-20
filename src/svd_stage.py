"""
svd_stage.py
============
Stage 1 of the pipeline: robust latent factorisation via the custom
FunkSVD model (L1 loss + L2 regularisation + bold-driver LR schedule),
stabilised with multi-start ("best of N") initialisation as described
in Section 3.2.3 of the paper.
"""

from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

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

    Passing n_starts=1 reproduces the "without stabilisation" arm of
    Table 1 in the paper; n_starts=5 reproduces the "Best of 5" arm.

    Returns
    -------
    best_model : FunkSVD
    best_val_mae : float
    all_val_maes : list[float]  -- one entry per start, used for the
        multi-start stabilisation diagnostics (Fig. 2 / Table 1).
    """
    best_model = None
    best_val_mae = float("inf")
    all_val_maes = []

    for k in range(n_starts):
        seed = base_seed * 1000 + k  # deterministic, distinct per start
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
            # NOTE: verbose=0, not -1. FunkSVD.fit()'s periodic-log gate is
            # `if verbose != 0 and i % verbose == 0`. Passing verbose=-1
            # looks like "fully silent" but Python defines i % -1 == 0 for
            # every i, so that gate becomes true on EVERY epoch -- the
            # opposite of silent. verbose=0 correctly skips the periodic
            # logs; the (separately-gated, `verbose != -1`) early-stopping
            # message will still print once if a run actually stops early,
            # which is fine for a multi-start loop.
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
    vectors (Eq. 4-5), falling back to the mean/median embedding for IDs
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


def cross_fit_funksvd_stage(
    X_train: pd.DataFrame, y_rt_train: pd.Series, y_tp_train: pd.Series,
    X_valid: pd.DataFrame, y_rt_valid: pd.Series, y_tp_valid: pd.Series,
    svd_rt_cfg: dict, svd_tp_cfg: dict,
    k_folds: int = 5, n_starts: int = 3, base_seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, float, float]:
    """Perform K-fold cross-fitting on the training set (X_train) to generate
    leakage-free out-of-fold Stage-1 SVD latent features and point predictions.

    For each fold f in 1..K:
      1. Train multi-start FunkSVD RT & TP on the other K-1 folds (using n_starts seeds).
      2. Predict fold f's RT and TP point predictions from that fold's SVD model.
      3. Extract fold f's RT and TP latent embeddings [p_u || q_s] from that fold's SVD model.

    Returns
    -------
    train_rt_lat : pd.DataFrame (latent factors for RT on X_train)
    train_tp_lat : pd.DataFrame (latent factors for TP on X_train)
    rt_svd_pred : pd.Series (out-of-fold RT predictions on X_train)
    tp_svd_pred : pd.Series (out-of-fold TP predictions on X_train)
    rt_fit_time_s : float (total RT fitting time in seconds across folds)
    tp_fit_time_s : float (total TP fitting time in seconds across folds)
    """
    n = len(X_train)
    k_folds = min(k_folds, n) if n > 1 else 1
    if k_folds < 2:
        raise ValueError("Training set too small for cross-fitting SVD (need >= 2 rows).")

    kf = KFold(n_splits=k_folds, shuffle=True, random_state=base_seed + 100)

    rt_k = svd_rt_cfg["n_factors"]
    tp_k = svd_tp_cfg["n_factors"]
    rt_cols = [f"rt_u_factor_{i}" for i in range(rt_k)] + [f"rt_v_factor_{i}" for i in range(rt_k)]
    tp_cols = [f"tp_u_factor_{i}" for i in range(tp_k)] + [f"tp_v_factor_{i}" for i in range(tp_k)]

    rt_lat_arr = np.zeros((n, 2 * rt_k), dtype=np.float32)
    tp_lat_arr = np.zeros((n, 2 * tp_k), dtype=np.float32)
    rt_preds = np.zeros(n, dtype=np.float32)
    tp_preds = np.zeros(n, dtype=np.float32)

    total_rt_time = 0.0
    total_tp_time = 0.0

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X_train)):
        X_tr_f = X_train.iloc[tr_idx]
        y_rt_tr_f = y_rt_train.iloc[tr_idx]
        y_tp_tr_f = y_tp_train.iloc[tr_idx]
        X_va_f = X_train.iloc[va_idx]

        # Train RT SVD on K-1 folds
        t0 = time.perf_counter()
        model_rt, _, _ = train_funksvd_multi_start(
            X_tr_f, y_rt_tr_f, X_valid, y_rt_valid,
            n_starts=n_starts, base_seed=base_seed * 100 + fold_idx * 10,
            bias_strategy="mean", **svd_rt_cfg,
        )
        total_rt_time += time.perf_counter() - t0

        # Train TP SVD on K-1 folds
        t0 = time.perf_counter()
        model_tp, _, _ = train_funksvd_multi_start(
            X_tr_f, y_tp_tr_f, X_valid, y_tp_valid,
            n_starts=n_starts, base_seed=base_seed * 100 + fold_idx * 10 + 1,
            bias_strategy="median", **svd_tp_cfg,
        )
        total_tp_time += time.perf_counter() - t0

        # Out-of-fold point predictions
        rt_preds[va_idx] = model_rt.predict(X_va_f)
        tp_preds[va_idx] = model_tp.predict(X_va_f)

        # Out-of-fold latent factor embeddings
        f_rt_lat, _ = extract_latent_features_df(X_va_f, model_rt, "rt", "mean")
        rt_lat_arr[va_idx] = f_rt_lat.values

        f_tp_lat, _ = extract_latent_features_df(X_va_f, model_tp, "tp", "median")
        tp_lat_arr[va_idx] = f_tp_lat.values

    train_rt_lat = pd.DataFrame(rt_lat_arr, columns=rt_cols, index=X_train.index)
    train_tp_lat = pd.DataFrame(tp_lat_arr, columns=tp_cols, index=X_train.index)
    rt_svd_pred = pd.Series(rt_preds, index=X_train.index, dtype="float32")
    tp_svd_pred = pd.Series(tp_preds, index=X_train.index, dtype="float32")

    return train_rt_lat, train_tp_lat, rt_svd_pred, tp_svd_pred, total_rt_time, total_tp_time

