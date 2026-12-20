"""
experiment_runner.py
=====================
Runs the full sweep over training densities x random seeds described in
Section 4 of the paper, and writes results incrementally to a checkpoint
CSV so a crash never loses completed runs (each density/seed cell can
take from a few seconds up to ~30 minutes at 20% density, so this
matters a lot in practice).

The heavy lifting for one already-split (train/valid/test) cell lives
in `run_pipeline_on_split`, which is reused both by the standalone
density-sweep (`run_single_density_seed` / `run_experiment`) and by the
PE-FGL-aligned adapter in pefgl_adapter.py -- this guarantees both
pipelines run *exactly* the same modelling code, only the splitting
differs.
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
from svd_stage import train_funksvd_multi_start, extract_latent_features_df, cross_fit_funksvd_stage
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
    chain_mode: str = "pure",
    run_no_chain_ablation: bool = False,
    cross_fit: bool = True,
    cross_fit_k: int = 5,
    cross_fit_n_starts: int = 3,
) -> dict:
    """Run Stage 1 (multi-start SVD) + Stage 2 (chained LightGBM) on an
    already-split train/valid/test cell. `y_*` must each have columns
    ['response time', 'throughput'].

    chain_mode:
      - 'pure' (default, Variant D): Pure TP model (metadata + TP latents)
        chained into RT model (metadata + RT latents + chain_tp_pred).
        Zero RT leakage into Step 1; zero raw TP latents in Step 2.
      - 'full' (legacy Variant C): Full cross-QoS inputs in both stages.
      - 'none' (Variant A): Unchained RT model.
    """
    y_rt_train, y_tp_train = y_train["response time"], y_train["throughput"]
    y_rt_valid, y_tp_valid = y_valid["response time"], y_valid["throughput"]
    y_rt_test, y_tp_test = y_test["response time"], y_test["throughput"]

    # ---- Stage 1: multi-start FunkSVD for both metrics (full training partition) ----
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

    # ---- Validation and Test features (always from full model -> leakage-free) ----
    valid_rt_lat, _ = extract_latent_features_df(X_valid_feat, svd_rt, "rt", "mean")
    test_rt_lat, rt_lat_cols = extract_latent_features_df(X_test_feat, svd_rt, "rt", "mean")

    valid_tp_lat, _ = extract_latent_features_df(X_valid_feat, svd_tp, "tp", "median")
    test_tp_lat, tp_lat_cols = extract_latent_features_df(X_test_feat, svd_tp, "tp", "median")

    def _svd_preds(model, X, target_index):
        return pd.Series(model.predict(X), index=target_index, dtype="float32")

    valid_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_valid, X_valid_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_valid, X_valid_feat.index),
    })
    test_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_test, X_test_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_test, X_test_feat.index),
    })

    # ---- Train features: Cross-fitted vs In-sample ----
    if cross_fit:
        train_rt_lat, train_tp_lat, train_rt_pred_s, train_tp_pred_s, cf_rt_t, cf_tp_t = cross_fit_funksvd_stage(
            X_train, y_rt_train, y_tp_train,
            X_valid, y_rt_valid, y_tp_valid,
            svd_rt_cfg, svd_tp_cfg,
            k_folds=cross_fit_k, n_starts=cross_fit_n_starts, base_seed=seed,
        )
        train_rt_lat.index = X_train_feat.index
        train_tp_lat.index = X_train_feat.index
        train_preds = pd.DataFrame({
            "rt_svd_pred": pd.Series(train_rt_pred_s.values, index=X_train_feat.index, dtype="float32"),
            "tp_svd_pred": pd.Series(train_tp_pred_s.values, index=X_train_feat.index, dtype="float32"),
        })
        svd_rt_time += cf_rt_t
        svd_tp_time += cf_tp_t
    else:
        train_rt_lat, _ = extract_latent_features_df(X_train_feat, svd_rt, "rt", "mean")
        train_tp_lat, _ = extract_latent_features_df(X_train_feat, svd_tp, "tp", "median")
        train_preds = pd.DataFrame({
            "rt_svd_pred": _svd_preds(svd_rt, X_train, X_train_feat.index),
            "tp_svd_pred": _svd_preds(svd_tp, X_train, X_train_feat.index),
        })

    X_train_final = pd.concat([X_train_feat, train_rt_lat, train_tp_lat, train_preds], axis=1)
    X_valid_final = pd.concat([X_valid_feat, valid_rt_lat, valid_tp_lat, valid_preds], axis=1)
    X_test_final = pd.concat([X_test_feat, test_rt_lat, test_tp_lat, test_preds], axis=1)

    # ---- Feature Selection by Chaining Architecture Mode ----
    if chain_mode == "pure":
        # Variant D: Pure TP model (zero RT inputs), Pure RT model (zero raw TP latents)
        num_features_tp = NUM_FEATURES + tp_lat_cols + ["tp_svd_pred"]
        num_features_rt = NUM_FEATURES + rt_lat_cols + ["rt_svd_pred", "chain_tp_pred"]
        num_features_rt_no_chain = NUM_FEATURES + rt_lat_cols + ["rt_svd_pred"]
    elif chain_mode == "full":
        # Variant C: Full bidirectional inputs in both stages
        num_features_tp = NUM_FEATURES + rt_lat_cols + tp_lat_cols + ["rt_svd_pred", "tp_svd_pred"]
        num_features_rt = num_features_tp + ["chain_tp_pred"]
        num_features_rt_no_chain = num_features_tp
    elif chain_mode == "none":
        # Variant A: No chaining at all
        num_features_tp = NUM_FEATURES + tp_lat_cols + ["tp_svd_pred"]
        num_features_rt = NUM_FEATURES + rt_lat_cols + ["rt_svd_pred"]
        num_features_rt_no_chain = num_features_rt
    else:
        raise ValueError(f"Unknown chain_mode: '{chain_mode}'. Expected 'pure', 'full', or 'none'.")

    # ---- Stage 2a: Throughput LightGBM with K-fold OOF Chaining ----
    if chain_mode != "none":
        tp_oof_train, tp_pred_valid, tp_pred_test, lgbm_tp_time = fit_tp_with_oof(
            X_train_final, y_tp_train, X_valid_final, y_tp_valid, X_test_final,
            num_features_tp, tp_te_smoothing, tp_lgbm_params, seed=seed,
        )

        # ---- Stage 2b: Response-Time LightGBM, Chained on OOF Throughput ----
        X_train_stage2 = X_train_final.assign(chain_tp_pred=tp_oof_train)
        X_valid_stage2 = X_valid_final.assign(chain_tp_pred=tp_pred_valid)
        X_test_stage2 = X_test_final.assign(chain_tp_pred=tp_pred_test)

        rt_pred_test, lgbm_rt_time = fit_rt_stage(
            X_train_stage2, y_rt_train, X_valid_stage2, y_rt_valid, X_test_stage2,
            num_features_rt, rt_te_smoothing, rt_lgbm_params, seed=seed,
        )
    else:
        tp_pred_test = svd_tp_pred_test
        lgbm_tp_time = 0.0
        rt_pred_test, lgbm_rt_time = fit_rt_stage(
            X_train_final, y_rt_train, X_valid_final, y_rt_valid, X_test_final,
            num_features_rt, rt_te_smoothing, rt_lgbm_params, seed=seed,
        )

    rt_test_mean = float(np.mean(y_rt_test))
    tp_test_mean = float(np.mean(y_tp_test))

    svd_rt_mae_val = float(mean_absolute_error(y_rt_test, svd_rt_pred_test))
    svd_rt_rmse_val = float(_rmse(y_rt_test, svd_rt_pred_test))
    svd_rt_nmae_val = float(svd_rt_mae_val / rt_test_mean)

    svd_tp_mae_val = float(mean_absolute_error(y_tp_test, svd_tp_pred_test))
    svd_tp_rmse_val = float(_rmse(y_tp_test, svd_tp_pred_test))
    svd_tp_nmae_val = float(svd_tp_mae_val / tp_test_mean)

    lgbm_tp_mae_val = float(mean_absolute_error(y_tp_test, tp_pred_test))
    lgbm_tp_rmse_val = float(_rmse(y_tp_test, tp_pred_test))
    lgbm_tp_nmae_val = float(lgbm_tp_mae_val / tp_test_mean)

    lgbm_rt_mae_val = float(mean_absolute_error(y_rt_test, rt_pred_test))
    lgbm_rt_rmse_val = float(_rmse(y_rt_test, rt_pred_test))
    lgbm_rt_nmae_val = float(lgbm_rt_mae_val / rt_test_mean)

    pipeline_fit_time_s = float(svd_rt_time + svd_tp_time + lgbm_tp_time + lgbm_rt_time)

    row = {
        "chain_mode": chain_mode,
        "seed": seed, "svd_n_starts": svd_n_starts, "cross_fit": cross_fit,
        "n_train": len(X_train), "n_valid": len(X_valid), "n_test": len(X_test),

        "svd_rt_val_mae_best": svd_rt_val_mae,
        "svd_rt_val_mae_all_starts": svd_rt_all_val_maes,
        "svd_tp_val_mae_best": svd_tp_val_mae,
        "svd_tp_val_mae_all_starts": svd_tp_all_val_maes,

        "svd_rt_mae": svd_rt_mae_val,
        "svd_rt_rmse": svd_rt_rmse_val,
        "svd_rt_nmae": svd_rt_nmae_val,
        "svd_rt_fit_time_s": svd_rt_time,

        "svd_tp_mae": svd_tp_mae_val,
        "svd_tp_rmse": svd_tp_rmse_val,
        "svd_tp_nmae": svd_tp_nmae_val,
        "svd_tp_fit_time_s": svd_tp_time,

        "lgbm_tp_mae": lgbm_tp_mae_val,
        "lgbm_tp_rmse": lgbm_tp_rmse_val,
        "lgbm_tp_nmae": lgbm_tp_nmae_val,
        "lgbm_tp_fit_time_s": lgbm_tp_time,

        "lgbm_rt_mae": lgbm_rt_mae_val,
        "lgbm_rt_rmse": lgbm_rt_rmse_val,
        "lgbm_rt_nmae": lgbm_rt_nmae_val,
        "lgbm_rt_fit_time_s": lgbm_rt_time,

        "pipeline_fit_time_s": pipeline_fit_time_s,
    }

    # ---- Optional 'No-Chain' ablation ----
    if run_no_chain_ablation:
        rt_pred_test_nc, lgbm_rt_time_nc = fit_rt_stage(
            X_train_final, y_rt_train, X_valid_final, y_rt_valid, X_test_final,
            num_features_rt_no_chain, rt_te_smoothing, rt_lgbm_params, seed=seed,
        )
        row["lgbm_rt_mae_no_chain"] = mean_absolute_error(y_rt_test, rt_pred_test_nc)
        row["lgbm_rt_rmse_no_chain"] = _rmse(y_rt_test, rt_pred_test_nc)
        row["lgbm_rt_fit_time_s_no_chain"] = lgbm_rt_time_nc

    del X_train_feat, X_valid_feat, X_test_feat
    del X_train_final, X_valid_final, X_test_final
    if chain_mode != "none":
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
    run_pipeline_on_split (svd_rt_cfg, svd_tp_cfg, chain_mode, etc.)."""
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
    chain_mode: str = "pure",
    **pipeline_kwargs,
) -> pd.DataFrame:
    """Sweep over `densities` x `seeds`, appending each completed cell to
    `checkpoint_path` immediately so progress survives a crash/restart."""
    svd_n_starts = pipeline_kwargs.get("svd_n_starts", 5)
    cross_fit = pipeline_kwargs.get("cross_fit", True)

    completed = set()
    if os.path.exists(checkpoint_path):
        done_df = pd.read_csv(checkpoint_path)
        has_cross_fit = "cross_fit" in done_df.columns
        has_chain_mode = "chain_mode" in done_df.columns
        for _, r in done_df.iterrows():
            c_cf = r["cross_fit"] if has_cross_fit else cross_fit
            c_cm = r["chain_mode"] if has_chain_mode else chain_mode
            completed.add((r["train_frac"], int(r["seed"]), int(r["svd_n_starts"]), c_cf, c_cm))

    total_cells = len(densities) * len(seeds)
    cell_idx = 0

    print(f"\nRunning Experiment Grid: {len(densities)} densities x {len(seeds)} seeds (chain_mode='{chain_mode}', cross_fit={cross_fit})")
    print(f"Checkpoints saving to: {checkpoint_path}")

    for frac in densities:
        for seed in seeds:
            cell_idx += 1
            if (frac, seed, svd_n_starts, cross_fit, chain_mode) in completed:
                print(f"[{cell_idx}/{total_cells}] Skipping completed cell: density={frac:.0%}, seed={seed}")
                continue

            t_cell_start = time.perf_counter()
            row = run_single_density_seed(
                frac, seed, X_all, y_all, users_df, services_df,
                valid_frac=valid_frac, chain_mode=chain_mode, **pipeline_kwargs,
            )
            row_df = pd.DataFrame([row])
            write_header = not os.path.exists(checkpoint_path)
            row_df.to_csv(checkpoint_path, mode="a", header=write_header, index=False)
            completed.add((frac, seed, svd_n_starts, cross_fit, chain_mode))

            cell_elapsed = time.perf_counter() - t_cell_start
            print(f"[{cell_idx}/{total_cells}] [done] density={frac:.0%}, seed={seed} | "
                  f"RT: MAE={row['lgbm_rt_mae']:.4f}, RMSE={row['lgbm_rt_rmse']:.4f}, NMAE={row['lgbm_rt_nmae']:.4f} | "
                  f"TP: MAE={row['lgbm_tp_mae']:.4f}, RMSE={row['lgbm_tp_rmse']:.4f}, NMAE={row['lgbm_tp_nmae']:.4f} | "
                  f"Fit Time={row['pipeline_fit_time_s']:.1f}s (Total: {cell_elapsed:.1f}s)", flush=True)

    return pd.read_csv(checkpoint_path)

