"""
experiment_runner.py
=====================
Runs the full sweep over training densities x random seeds described in
the paper, and writes results incrementally to a checkpoint CSV so a 
crash never loses completed runs.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from data_prep import build_feature_frame, split_train_valid, NUM_FEATURES
from svd_stage import train_funksvd_multi_start, extract_latent_features_df
from chain_stage import fit_tp_with_oof, fit_rt_stage


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_pipeline_on_split(
    X_train: pd.DataFrame, y_train: pd.DataFrame,
    X_valid: pd.DataFrame, y_valid: pd.DataFrame,
    X_test: pd.DataFrame, y_test: pd.DataFrame,
    seed: int,
    users_df: pd.DataFrame, services_df: pd.DataFrame,
    svd_rt_cfg: dict, svd_tp_cfg: dict,
    tp_lgbm_params: dict, rt_lgbm_params: dict,
    tp_te_smoothing: float, rt_te_smoothing: float,
    svd_n_starts: int = 5,
    run_no_chain_ablation: bool = True,
) -> dict:
    """Run Stage 1 (multi-start SVD) + Stage 2 (chained LightGBM) on an
    already-split train/valid/test cell. `y_*` must each have columns
    ['response time', 'throughput'].
    """
    y_rt_train, y_tp_train = y_train["response time"], y_train["throughput"]
    y_rt_valid, y_tp_valid = y_valid["response time"], y_valid["throughput"]
    y_rt_test, y_tp_test = y_test["response time"], y_test["throughput"]

    # ---- Stage 1: multi-start FunkSVD for both metrics ----
    t0 = time.perf_counter()
    svd_rt, svd_rt_val_mae, svd_rt_all_val_maes = train_funksvd_multi_start(
        X_train, y_rt_train, X_valid, y_rt_valid,
        n_starts=svd_n_starts, base_seed=seed, bias_strategy="mean",
        **svd_rt_cfg,
    )
    svd_rt_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    svd_tp, svd_tp_val_mae, svd_tp_all_val_maes = train_funksvd_multi_start(
        X_train, y_tp_train, X_valid, y_tp_valid,
        n_starts=svd_n_starts, base_seed=seed, bias_strategy="median",
        **svd_tp_cfg,
    )
    svd_tp_time = time.perf_counter() - t0

    svd_rt_pred_test = np.clip(svd_rt.predict(X_test).astype(np.float32), 0.0, None)
    svd_tp_pred_test = np.clip(svd_tp.predict(X_test).astype(np.float32), 0.0, 1000.0)

    # ---- Metadata feature frames (+ distance_km) ----
    X_train_feat = build_feature_frame(X_train, y_rt_train, users_df, services_df)
    X_valid_feat = build_feature_frame(X_valid, y_rt_valid, users_df, services_df)
    X_test_feat = build_feature_frame(X_test, y_rt_test, users_df, services_df)

    # ---- Latent features + base SVD point predictions ----
    train_rt_lat, rt_lat_cols = extract_latent_features_df(X_train_feat, svd_rt, "rt", "mean")
    valid_rt_lat, _ = extract_latent_features_df(X_valid_feat, svd_rt, "rt", "mean")
    test_rt_lat, _ = extract_latent_features_df(X_test_feat, svd_rt, "rt", "mean")

    train_tp_lat, tp_lat_cols = extract_latent_features_df(X_train_feat, svd_tp, "tp", "median")
    valid_tp_lat, _ = extract_latent_features_df(X_valid_feat, svd_tp, "tp", "median")
    test_tp_lat, _ = extract_latent_features_df(X_test_feat, svd_tp, "tp", "median")

    def _svd_preds(model, X, target_index):
        return pd.Series(model.predict(X), index=target_index, dtype="float32")

    train_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_train, X_train_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_train, X_train_feat.index),
    })
    valid_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_valid, X_valid_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_valid, X_valid_feat.index),
    })
    test_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_test, X_test_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_test, X_test_feat.index),
    })

    X_train_final = pd.concat([X_train_feat, train_rt_lat, train_tp_lat, train_preds], axis=1)
    X_valid_final = pd.concat([X_valid_feat, valid_rt_lat, valid_tp_lat, valid_preds], axis=1)
    X_test_final = pd.concat([X_test_feat, test_rt_lat, test_tp_lat, test_preds], axis=1)

    num_features_direct = NUM_FEATURES + rt_lat_cols + tp_lat_cols + ["rt_svd_pred", "tp_svd_pred"]

    # ---- Stage 2a: throughput LightGBM with K-fold OOF chaining ----
    tp_oof_train, tp_pred_valid, tp_pred_test, lgbm_tp_time = fit_tp_with_oof(
        X_train_final, y_tp_train, X_valid_final, y_tp_valid, X_test_final,
        num_features_direct, tp_te_smoothing, tp_lgbm_params, seed=seed,
    )

    # ---- Stage 2b: response-time LightGBM, chained on OOF throughput ----
    X_train_stage2 = X_train_final.assign(chain_tp_pred=tp_oof_train)
    X_valid_stage2 = X_valid_final.assign(chain_tp_pred=tp_pred_valid)
    X_test_stage2 = X_test_final.assign(chain_tp_pred=tp_pred_test)
    num_features_stg2 = num_features_direct + ["chain_tp_pred"]

    rt_pred_test, lgbm_rt_time = fit_rt_stage(
        X_train_stage2, y_rt_train, X_valid_stage2, y_rt_valid, X_test_stage2,
        num_features_stg2, rt_te_smoothing, rt_lgbm_params, seed=seed,
    )

    row = {
        "seed": seed, "svd_n_starts": svd_n_starts,
        "n_train": len(X_train), "n_valid": len(X_valid), "n_test": len(X_test),

        "svd_rt_val_mae_best": svd_rt_val_mae,
        "svd_rt_val_mae_all_starts": svd_rt_all_val_maes,
        "svd_tp_val_mae_best": svd_tp_val_mae,
        "svd_tp_val_mae_all_starts": svd_tp_all_val_maes,

        "svd_rt_mae": mean_absolute_error(y_rt_test, svd_rt_pred_test),
        "svd_rt_rmse": _rmse(y_rt_test, svd_rt_pred_test),
        "svd_rt_fit_time_s": svd_rt_time,
        "svd_tp_mae": mean_absolute_error(y_tp_test, svd_tp_pred_test),
        "svd_tp_rmse": _rmse(y_tp_test, svd_tp_pred_test),
        "svd_tp_fit_time_s": svd_tp_time,

        "lgbm_tp_mae": mean_absolute_error(y_tp_test, tp_pred_test),
        "lgbm_tp_rmse": _rmse(y_tp_test, tp_pred_test),
        "lgbm_tp_fit_time_s": lgbm_tp_time,

        "lgbm_rt_mae": mean_absolute_error(y_rt_test, rt_pred_test),
        "lgbm_rt_rmse": _rmse(y_rt_test, rt_pred_test),
        "lgbm_rt_fit_time_s": lgbm_rt_time,
    }

    if run_no_chain_ablation:
        rt_pred_test_nc, lgbm_rt_time_nc = fit_rt_stage(
            X_train_final, y_rt_train, X_valid_final, y_rt_valid, X_test_final,
            num_features_direct, rt_te_smoothing, rt_lgbm_params, seed=seed,
        )
        row["lgbm_rt_mae_no_chain"] = mean_absolute_error(y_rt_test, rt_pred_test_nc)
        row["lgbm_rt_rmse_no_chain"] = _rmse(y_rt_test, rt_pred_test_nc)
        row["lgbm_rt_fit_time_s_no_chain"] = lgbm_rt_time_nc

    del X_train_feat, X_valid_feat, X_test_feat
    del X_train_final, X_valid_final, X_test_final
    del X_train_stage2, X_valid_stage2, X_test_stage2
    gc.collect()
    return row


def run_single_density_seed(
    frac: float, seed: int,
    X_all: pd.DataFrame, y_all: pd.DataFrame,
    users_df: pd.DataFrame, services_df: pd.DataFrame,
    valid_frac: float = 0.05,
    **pipeline_kwargs,
) -> dict:
    """Carve out a (train_frac, seed) cell from the full pool, then run
    the pipeline on it. `pipeline_kwargs` are forwarded to
    run_pipeline_on_split (svd_rt_cfg, svd_tp_cfg, etc.)."""
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X_all, y_all, train_size=frac, random_state=seed,
    )
    X_train, X_valid, y_train, y_valid = split_train_valid(
        X_train_all, y_train_all, valid_frac=valid_frac, seed=seed + 1000,
    )

    row = run_pipeline_on_split(
        X_train, y_train, X_valid, y_valid, X_test, y_test, seed,
        users_df, services_df, **pipeline_kwargs,
    )
    row.update({
        "train_frac": frac, "n_train_all": len(X_train_all),
    })
    return row


def run_experiment(
    densities: Iterable[float], seeds: Iterable[int],
    X_all: pd.DataFrame, y_all: pd.DataFrame,
    users_df: pd.DataFrame, services_df: pd.DataFrame,
    checkpoint_path: str = "results_checkpoint.csv",
    valid_frac: float = 0.05,
    **pipeline_kwargs,
) -> pd.DataFrame:
    """Sweep over `densities` x `seeds`, appending each completed cell to
    `checkpoint_path` immediately so progress survives a crash/restart."""
    svd_n_starts = pipeline_kwargs.get("svd_n_starts", 5)

    if os.path.exists(checkpoint_path):
        done_df = pd.read_csv(checkpoint_path)
        completed = set(zip(done_df["train_frac"], done_df["seed"], done_df["svd_n_starts"]))
    else:
        completed = set()

    for frac in densities:
        for seed in seeds:
            if (frac, seed, svd_n_starts) in completed:
                continue

            row = run_single_density_seed(
                frac, seed, X_all, y_all, users_df, services_df,
                valid_frac=valid_frac, **pipeline_kwargs,
            )
            row_df = pd.DataFrame([row])
            write_header = not os.path.exists(checkpoint_path)
            row_df.to_csv(checkpoint_path, mode="a", header=write_header, index=False)

            total_time = (row["svd_rt_fit_time_s"] + row["svd_tp_fit_time_s"]
                          + row["lgbm_tp_fit_time_s"] + row["lgbm_rt_fit_time_s"])
            print(f"[done] density={frac:.0%} seed={seed} "
                  f"RT-MAE={row['lgbm_rt_mae']:.4f} (cell time: {total_time:.1f}s)")

    return pd.read_csv(checkpoint_path)
