"""
chain_stage.py
==============
Stage 2 of the pipeline: leakage-aware LightGBM regressor chain
(Section 3.3 of the paper).

`fit_tp_with_oof` trains the throughput model with K-fold
out-of-fold prediction on the training partition (Eq. 8-9) plus a
single model fit on the full training partition for the valid/test
predictions.

`fit_rt_stage` trains the response-time model on whatever feature
frame it is given -- pass a frame that includes `chain_tp_pred` for
the proposed chain (Eq. 10-11), or one without it for the 'No-Chain'
ablation (Section 4.6).
"""

from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.model_selection import KFold

from data_prep import build_preprocessor, CAT_INDICES


def fit_tp_with_oof(
    X_train_df: pd.DataFrame, y_train: pd.Series,
    X_valid_df: pd.DataFrame, y_valid: pd.Series,
    X_test_df: pd.DataFrame,
    num_cols: List[str], te_smoothing: float, lgbm_params: dict,
    n_splits: int = 7, seed: int = 0,
    clip_range: Tuple[float, float] = (0.0, 1000.0),
    stopping_rounds: int = 30,
):
    """Returns (oof_train_pred, valid_pred, test_pred, total_fit_time_s)."""
    n = len(X_train_df)
    n_splits = min(n_splits, n) if n > 1 else 1
    if n_splits < 2:
        raise ValueError("Training set too small for OOF chaining (need >= 2 rows).")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + 2000)
    oof_pred = np.zeros(n, dtype=np.float32)
    fit_time = 0.0

    for tr_idx, va_idx in kf.split(X_train_df):
        X_fold_tr, y_fold_tr = X_train_df.iloc[tr_idx], y_train.iloc[tr_idx]
        X_fold_va, y_fold_va = X_train_df.iloc[va_idx], y_train.iloc[va_idx]

        pre = build_preprocessor(te_smoothing, num_cols)
        X_fold_tr_t = pre.fit_transform(X_fold_tr, y_fold_tr.values)
        X_fold_va_t = pre.transform(X_fold_va)

        model = LGBMRegressor(
            **lgbm_params, n_estimators=10000, objective="regression_l1",
            random_state=seed + 3000, n_jobs=-1, verbosity=-1,
        )
        t0 = time.perf_counter()
        model.fit(
            X_fold_tr_t, y_fold_tr.values,
            eval_set=[(X_fold_va_t, y_fold_va.values)],
            categorical_feature=CAT_INDICES,
            callbacks=[early_stopping(stopping_rounds=stopping_rounds, verbose=False), log_evaluation(period=0)],
        )
        fit_time += time.perf_counter() - t0
        oof_pred[va_idx] = model.predict(X_fold_va_t).astype(np.float32)

    # Full-training-partition model, used only for the valid/test predictions
    pre_full = build_preprocessor(te_smoothing, num_cols)
    X_tr_t = pre_full.fit_transform(X_train_df, y_train.values)
    X_va_t = pre_full.transform(X_valid_df)
    X_te_t = pre_full.transform(X_test_df)

    model_full = LGBMRegressor(
        **lgbm_params, n_estimators=10000, objective="regression_l1",
        random_state=seed + 4000, n_jobs=-1, verbosity=-1,
    )
    t0 = time.perf_counter()
    model_full.fit(
        X_tr_t, y_train.values,
        eval_set=[(X_va_t, y_valid.values)],
        categorical_feature=CAT_INDICES,
        callbacks=[early_stopping(stopping_rounds=stopping_rounds, verbose=False), log_evaluation(period=0)],
    )
    fit_time += time.perf_counter() - t0

    pred_va = model_full.predict(X_va_t).astype(np.float32)
    pred_te = model_full.predict(X_te_t).astype(np.float32)

    lo, hi = clip_range
    oof_pred = np.clip(oof_pred, lo, hi)
    pred_va = np.clip(pred_va, lo, hi)
    pred_te = np.clip(pred_te, lo, hi)
    return oof_pred, pred_va, pred_te, fit_time


def fit_rt_stage(
    X_train_df: pd.DataFrame, y_train: pd.Series,
    X_valid_df: pd.DataFrame, y_valid: pd.Series,
    X_test_df: pd.DataFrame,
    num_cols: List[str], te_smoothing: float, lgbm_params: dict,
    seed: int = 0, clip_min: float = 0.0, stopping_rounds: int = 40,
):
    """Final response-time model. Pass X_*_df with or without
    `chain_tp_pred` in num_cols to switch between the proposed chain
    and the 'No-Chain' ablation."""
    pre = build_preprocessor(te_smoothing, num_cols)
    X_tr_t = pre.fit_transform(X_train_df, y_train.values)
    X_va_t = pre.transform(X_valid_df)
    X_te_t = pre.transform(X_test_df)

    model = LGBMRegressor(
        **lgbm_params, n_estimators=10000, objective="regression_l1",
        random_state=seed + 5000, n_jobs=-1, verbosity=-1,
    )
    t0 = time.perf_counter()
    model.fit(
        X_tr_t, y_train.values,
        eval_set=[(X_va_t, y_valid.values)],
        categorical_feature=CAT_INDICES,
        callbacks=[early_stopping(stopping_rounds=stopping_rounds, verbose=False), log_evaluation(period=0)],
    )
    fit_time = time.perf_counter() - t0

    pred_test = model.predict(X_te_t).astype(np.float32)
    pred_test = np.clip(pred_test, clip_min, None)
    return pred_test, fit_time
