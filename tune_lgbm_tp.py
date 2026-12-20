"""
tune_lgbm_tp.py
===============
Fast Optuna Bayesian optimization script for LightGBM Throughput (TP) hyperparameters
on Stage-1 cross-fitted feature representations.

Optimizes:
  - learning_rate: [0.01, 0.3]
  - num_leaves: [15, 255]
  - max_depth: [3, 16]
  - min_child_samples: [10, 200]
  - subsample: [0.5, 1.0]
  - colsample_bytree: [0.4, 1.0]
  - reg_alpha: [1e-8, 10.0]
  - reg_lambda: [1e-8, 10.0]
  - te_smoothing: [0.5, 50.0]

Speed optimization:
  - Pre-computes Stage-1 SVD cross-fitted features, TF-IDF, and Ordinal Encoding once.
  - Only TargetEncoder and LightGBM fit are evaluated inside the trial loop.
  - Evaluates full 7-fold OOF and test MAE on the best parameters at the end.
"""

from __future__ import annotations

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
import category_encoders as ce
from sklearn.feature_extraction.text import TfidfVectorizer
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Ensure files directory is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_prep import load_wsdream_raw, split_train_valid, build_feature_frame, CAT_COLS
from svd_stage import train_funksvd_multi_start, extract_latent_features_df, cross_fit_funksvd_stage
from chain_stage import fit_tp_with_oof
import configs


def prepare_cached_features(frac: float = 0.05, seed: int = 0, valid_frac: float = 0.05, cross_fit_k: int = 5):
    """Pre-compute Stage-1 SVD cross-fitting and static text/categorical features."""
    dataset_dir = os.path.join(os.path.dirname(current_dir), 'dataset')
    if not os.path.exists(dataset_dir):
        dataset_dir = 'dataset'

    print(f"Loading raw dataset from {dataset_dir}...", flush=True)
    X_all, y_all, users_df, services_df = load_wsdream_raw(dataset_dir)

    print(f"Splitting dataset (frac={frac:.0%}, seed={seed})...", flush=True)
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X_all, y_all, train_size=frac, random_state=seed,
    )
    X_train, X_valid, y_train, y_valid = split_train_valid(
        X_train_all, y_train_all, valid_frac=valid_frac, seed=seed + 1000,
    )

    y_rt_train, y_tp_train = y_train["response time"], y_train["throughput"]
    y_rt_valid,     y_tp_valid = y_valid["response time"], y_valid["throughput"]
    y_rt_test, y_tp_test = y_test["response time"], y_test["throughput"]

    # 1. Full training partition SVD for validation/test sets
    print("Fitting Stage-1 SVD on full training partition...", flush=True)
    svd_rt, _, _ = train_funksvd_multi_start(
        X_train, y_rt_train, X_valid, y_rt_valid,
        n_starts=5, base_seed=seed, bias_strategy="mean",
        **configs.SVD_RT_CFG,
    )
    svd_tp, _, _ = train_funksvd_multi_start(
        X_train, y_tp_train, X_valid, y_tp_valid,
        n_starts=5, base_seed=seed, bias_strategy="median",
        **configs.SVD_TP_CFG,
    )

    # 2. Metadata feature frames
    X_train_feat = build_feature_frame(X_train, y_rt_train, users_df, services_df)
    X_valid_feat = build_feature_frame(X_valid, y_rt_valid, users_df, services_df)
    X_test_feat = build_feature_frame(X_test, y_rt_test, users_df, services_df)

    # 3. Valid & Test latent features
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

    # 4. Out-of-fold training features via cross-fitting
    print(f"Generating K={cross_fit_k} cross-fitted OOF Stage-1 features...", flush=True)
    train_rt_lat, train_tp_lat, train_rt_pred_s, train_tp_pred_s, _, _ = cross_fit_funksvd_stage(
        X_train, y_rt_train, y_tp_train,
        X_valid, y_rt_valid, y_tp_valid,
        configs.SVD_RT_CFG, configs.SVD_TP_CFG,
        k_folds=cross_fit_k, n_starts=3, base_seed=seed,
    )
    train_rt_lat.index = X_train_feat.index
    train_tp_lat.index = X_train_feat.index
    train_preds = pd.DataFrame({
        "rt_svd_pred": pd.Series(train_rt_pred_s.values, index=X_train_feat.index, dtype="float32"),
        "tp_svd_pred": pd.Series(train_tp_pred_s.values, index=X_train_feat.index, dtype="float32"),
    })

    # 5. Assemble final feature frames
    X_tr = pd.concat([X_train_feat, train_rt_lat, train_tp_lat, train_preds], axis=1)
    X_va = pd.concat([X_valid_feat, valid_rt_lat, valid_tp_lat, valid_preds], axis=1)
    X_te = pd.concat([X_test_feat, test_rt_lat, test_tp_lat, test_preds], axis=1)

    num_cols = ["distance_km", "rt_svd_pred", "tp_svd_pred"] + rt_lat_cols + tp_lat_cols

    # Pre-encode static TF-IDF and Ordinal Encoding once
    print("Pre-encoding static TF-IDF and Ordinal features...", flush=True)
    ord_enc = ce.OrdinalEncoder()
    X_tr_ord = ord_enc.fit_transform(X_tr[CAT_COLS]).astype(np.float32).values
    X_va_ord = ord_enc.transform(X_va[CAT_COLS]).astype(np.float32).values

    tfidf = TfidfVectorizer(max_features=41, analyzer="word")
    X_tr_tfidf = tfidf.fit_transform(X_tr["WSDL Address"]).toarray().astype(np.float32)
    X_va_tfidf = tfidf.transform(X_va["WSDL Address"]).toarray().astype(np.float32)

    X_tr_num = X_tr[num_cols].values.astype(np.float32)
    X_va_num = X_va[num_cols].values.astype(np.float32)

    # Static base matrices (everything except TargetEncoder)
    X_tr_static = np.hstack([X_tr_ord, X_tr_tfidf, X_tr_num])
    X_va_static = np.hstack([X_va_ord, X_va_tfidf, X_va_num])

    print(f"Ready for fast tuning! Training rows: {len(X_tr)}, Validation rows: {len(X_va)}", flush=True)

    return {
        "X_tr_df_cats": X_tr[CAT_COLS],
        "X_va_df_cats": X_va[CAT_COLS],
        "X_tr_static": X_tr_static,
        "X_va_static": X_va_static,
        "y_tr": y_tp_train.values.astype(np.float32),
        "y_va": y_tp_valid.values.astype(np.float32),
        "X_train_final": X_tr,
        "X_valid_final": X_va,
        "X_test_final": X_te,
        "y_tp_train": y_tp_train,
        "y_tp_valid": y_tp_valid,
        "y_tp_test": y_tp_test,
        "num_cols": num_cols,
        "seed": seed,
    }


def run_tuning(n_trials: int = 50, frac: float = 0.05, seed: int = 0, output_json: str = "best_tp_params.json"):
    data = prepare_cached_features(frac=frac, seed=seed)

    X_tr_cats = data["X_tr_df_cats"]
    X_va_cats = data["X_va_df_cats"]
    X_tr_static = data["X_tr_static"]
    X_va_static = data["X_va_static"]
    y_tr = data["y_tr"]
    y_va = data["y_va"]

    def objective(trial: optuna.Trial) -> float:
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        num_leaves = trial.suggest_int("num_leaves", 15, 255)
        max_depth = trial.suggest_int("max_depth", 3, 16)
        min_child_samples = trial.suggest_int("min_child_samples", 10, 200)
        subsample = trial.suggest_float("subsample", 0.5, 1.0)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.4, 1.0)
        reg_alpha = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True)
        reg_lambda = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True)
        te_smoothing = trial.suggest_float("te_smoothing", 0.5, 50.0)

        # Fast TargetEncoder transform
        te = ce.TargetEncoder(smoothing=te_smoothing)
        X_tr_te = te.fit_transform(X_tr_cats, y_tr).astype(np.float32).values
        X_va_te = te.transform(X_va_cats).astype(np.float32).values

        X_tr_all = np.hstack([X_tr_static, X_tr_te])
        X_va_all = np.hstack([X_va_static, X_va_te])

        model = LGBMRegressor(
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            n_estimators=10000,
            objective="regression_l1",
            random_state=seed + 3000,
            n_jobs=-1,
            verbosity=-1,
        )

        t0 = time.perf_counter()
        model.fit(
            X_tr_all, y_tr,
            eval_set=[(X_va_all, y_va)],
            callbacks=[early_stopping(stopping_rounds=30, verbose=False), log_evaluation(period=0)],
        )
        fit_time = time.perf_counter() - t0

        pred_va = np.clip(model.predict(X_va_all), 0.0, 1000.0)
        val_mae = float(mean_absolute_error(y_va, pred_va))

        trial.set_user_attr("val_mae", val_mae)
        trial.set_user_attr("best_iteration", model.best_iteration_)
        trial.set_user_attr("fit_time_s", fit_time)
        return val_mae

    print(f"\n=== Starting Optuna Hyperparameter Search ({n_trials} trials) ===", flush=True)
    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n" + "=" * 60, flush=True)
    print("=== TUNING COMPLETE ===", flush=True)
    print("=" * 60, flush=True)
    print(f"Best Trial #{study.best_trial.number}:")
    print(f"  Best Validation MAE: {study.best_value:.4f}")
    print(f"  Best Iteration: {study.best_trial.user_attrs.get('best_iteration', 'N/A')}")
    print(f"  Fit Time: {study.best_trial.user_attrs.get('fit_time_s', 0):.2f}s")
    print("\nBest Parameters found:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    # Build final config dictionary
    best_p = study.best_params.copy()
    best_te_smoothing = best_p.pop("te_smoothing")
    best_lgbm_params = {
        "learning_rate": round(best_p["learning_rate"], 4),
        "num_leaves": int(best_p["num_leaves"]),
        "max_depth": int(best_p["max_depth"]),
        "min_child_samples": int(best_p["min_child_samples"]),
        "subsample": round(best_p["subsample"], 4),
        "subsample_freq": 1,
        "colsample_bytree": round(best_p["colsample_bytree"], 4),
        "reg_alpha": round(best_p["reg_alpha"], 6),
        "reg_lambda": round(best_p["reg_lambda"], 6),
    }

    # Now evaluate full pipeline (7-fold OOF + test set) using the best parameters
    print("\nEvaluating full pipeline (7-fold OOF + Test evaluation) with best parameters...", flush=True)
    oof_pred, pred_va, pred_te, full_time = fit_tp_with_oof(
        X_train_df=data["X_train_final"],
        y_train=data["y_tp_train"],
        X_valid_df=data["X_valid_final"],
        y_valid=data["y_tp_valid"],
        X_test_df=data["X_test_final"],
        num_cols=data["num_cols"],
        te_smoothing=best_te_smoothing,
        lgbm_params=best_lgbm_params,
        n_splits=7,
        seed=seed,
        stopping_rounds=30,
    )

    oof_mae = float(mean_absolute_error(data["y_tp_train"], oof_pred))
    test_mae = float(mean_absolute_error(data["y_tp_test"], pred_te))

    print(f"  -> Out-of-fold Train MAE: {oof_mae:.4f}")
    print(f"  -> Held-out Test MAE: {test_mae:.4f}")

    result_payload = {
        "best_trial_number": study.best_trial.number,
        "best_val_mae": round(study.best_value, 4),
        "oof_train_mae": round(oof_mae, 4),
        "test_mae": round(test_mae, 4),
        "TP_TE_SMOOTHING": round(best_te_smoothing, 4),
        "TP_LGBM_PARAMS": best_lgbm_params,
    }

    out_path = os.path.join(current_dir, output_json)
    with open(out_path, "w") as f:
        json.dump(result_payload, f, indent=2)

    print(f"\nSaved best configuration to: {out_path}")
    print("\n--- Drop-in config for configs.py ---")
    print(f"TP_TE_SMOOTHING = {result_payload['TP_TE_SMOOTHING']}")
    print("TP_LGBM_PARAMS = " + json.dumps(best_lgbm_params, indent=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune LightGBM TP hyperparameters via Optuna.")
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna trials (default: 40)")
    parser.add_argument("--frac", type=float, default=0.05, help="Matrix density fraction (default: 0.05)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for train split (default: 0)")
    parser.add_argument("--output", type=str, default="best_tp_params.json", help="Output JSON file name")
    args = parser.parse_args()

    run_tuning(n_trials=args.trials, frac=args.frac, seed=args.seed, output_json=args.output)
