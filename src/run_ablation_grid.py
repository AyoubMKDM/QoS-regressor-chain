"""
run_ablation_grid.py
====================
CLI runner for ablation and chaining experiment variants A through G.

Examples:
  # Run all variants (A-G) on 5% density:
  python run_ablation_grid.py --variants all --densities 0.05 --seeds 0

  # Run specific variants:
  python run_ablation_grid.py --variants A B C --densities 0.05 0.1 --seeds 0 1 2

  # Save to custom checkpoint CSV:
  python run_ablation_grid.py --variants all --output my_ablation.csv
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_prep import load_wsdream_raw, split_train_valid
from ablation_suite import (
    AblationRegistry,
    ModularPipelineExecutor,
    build_feature_pool_from_split,
)
import configs


def run_ablation_grid(
    variants: list[str],
    densities: list[float],
    seeds: list[int],
    cross_fit: bool = True,
    checkpoint_csv: str = "ablation_results.csv",
    valid_frac: float = 0.05,
) -> pd.DataFrame:
    dataset_dir = os.path.join(os.path.dirname(current_dir), 'dataset')
    if not os.path.exists(dataset_dir):
        dataset_dir = 'dataset'

    print(f"Loading WSDream dataset from {dataset_dir}...", flush=True)
    X_all, y_all, users_df, services_df = load_wsdream_raw(dataset_dir)
    print(f"Data loaded: {X_all.shape[0]} interactions.\n", flush=True)

    # Resolve variant configurations from registry
    variant_configs = [AblationRegistry.get(v) for v in variants]
    executor = ModularPipelineExecutor(config_module=configs)

    records: list[dict] = []
    checkpoint_path = os.path.join(current_dir, checkpoint_csv)

    print("=" * 80)
    print(f"ABLATION GRID SWEEP: {len(variant_configs)} Variants x {len(densities)} Densities x {len(seeds)} Seeds")
    print(f"Variants: {[v.variant_id + ' (' + v.name + ')' for v in variant_configs]}")
    print(f"Cross-Fitting: {cross_fit}")
    print(f"Checkpoint Path: {checkpoint_path}")
    print("=" * 80 + "\n", flush=True)

    total_splits = len(densities) * len(seeds)
    split_count = 0

    for frac in densities:
        for seed in seeds:
            split_count += 1
            print(f"[{split_count}/{total_splits}] Preparing Split: Density={frac:.0%}, Seed={seed}...", flush=True)

            # Split dataset
            X_train_all, X_test, y_train_all, y_test = train_test_split(
                X_all, y_all, train_size=frac, random_state=seed,
            )
            X_train, X_valid, y_train, y_valid = split_train_valid(
                X_train_all, y_train_all, valid_frac=valid_frac, seed=seed + 1000,
            )

            y_rt_train, y_tp_train = y_train["response time"], y_train["throughput"]
            y_rt_valid, y_tp_valid = y_valid["response time"], y_valid["throughput"]
            y_rt_test, y_tp_test = y_test["response time"], y_test["throughput"]

            # Build FeaturePool once per (density, seed) split
            print("  -> Computing Stage-1 SVD representations...", flush=True)
            t_svd_start = time.perf_counter()
            feature_pool, svd_rt_time, svd_tp_time = build_feature_pool_from_split(
                X_train=X_train,
                X_valid=X_valid,
                X_test=X_test,
                y_rt_train=y_rt_train,
                y_tp_train=y_tp_train,
                y_rt_valid=y_rt_valid,
                y_tp_valid=y_tp_valid,
                y_rt_test=y_rt_test,
                y_tp_test=y_tp_test,
                users_df=users_df,
                services_df=services_df,
                svd_rt_cfg=configs.SVD_RT_CFG,
                svd_tp_cfg=configs.SVD_TP_CFG,
                cross_fit=cross_fit,
                cross_fit_k=5,
                cross_fit_n_starts=3,
                svd_n_starts=5,
                seed=seed,
            )
            total_svd_time = time.perf_counter() - t_svd_start
            print(f"  -> SVD complete in {total_svd_time:.1f}s. Evaluating variants...", flush=True)

            # Evaluate each variant on this split
            for v_cfg in variant_configs:
                t_var_start = time.perf_counter()
                res = executor.run_variant(
                    variant=v_cfg,
                    feature_pool=feature_pool,
                    y_train=y_train,
                    y_valid=y_valid,
                    y_test=y_test,
                    seed=seed,
                )
                var_time = time.perf_counter() - t_var_start

                res.update({
                    "density": frac,
                    "seed": seed,
                    "cross_fit": cross_fit,
                    "n_train": len(X_train),
                    "n_valid": len(X_valid),
                    "n_test": len(X_test),
                    "svd_rt_fit_time_s": svd_rt_time,
                    "svd_tp_fit_time_s": svd_tp_time,
                    "total_variant_time_s": var_time,
                })
                records.append(res)

                step1_info = f" [Step 1 {res.get('step1_target')}: {res.get('step1_test_mae', 0):.3f}]" if v_cfg.is_chained else ""
                print(f"     Variant {v_cfg.variant_id} ({v_cfg.name}): Final {res['final_target']} Test MAE = {res['final_test_mae']:.4f}, RMSE = {res['final_test_rmse']:.4f}{step1_info} ({var_time:.1f}s)", flush=True)

            # Save checkpoint after each split
            df_checkpoint = pd.DataFrame(records)
            df_checkpoint.to_csv(checkpoint_path, index=False)
            print(f"  -> Checkpoint updated ({len(records)} records saved to {checkpoint_path})\n", flush=True)

    df_results = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("ABLATION SUITE COMPLETE — SUMMARY TABLE")
    print("=" * 80)
    print_summary_table(df_results)
    return df_results


def print_summary_table(df: pd.DataFrame):
    """Prints a clean, formatted comparison table grouped by Variant and Density."""
    summary_rows = []
    grouped = df.groupby(["variant_id", "variant_name", "final_target", "density"])
    for (v_id, v_name, target, density), group in grouped:
        mae_mean = group["final_test_mae"].mean()
        mae_std = group["final_test_mae"].std()
        rmse_mean = group["final_test_rmse"].mean()
        rmse_std = group["final_test_rmse"].std()
        summary_rows.append({
            "Variant ID": v_id,
            "Variant Name": v_name,
            "Target": target,
            "Density": f"{density:.0%}",
            "Test MAE": f"{mae_mean:.4f} ± {0.0 if np.isnan(mae_std) else mae_std:.4f}",
            "Test RMSE": f"{rmse_mean:.4f} ± {0.0 if np.isnan(rmse_std) else rmse_std:.4f}",
        })

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run QoS Ablation Suite (Variants A through G).")
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["all"],
        help="List of variants to run (e.g. A B C D E F G or 'all')",
    )
    parser.add_argument(
        "--densities",
        type=float,
        nargs="+",
        default=configs.DENSITIES,
        help="List of matrix density fractions (default: all from configs)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=configs.SEEDS,
        help="List of random seeds (default: all from configs)",
    )
    parser.add_argument(
        "--cross_fit",
        action="store_true",
        default=True,
        help="Enable Stage-1 SVD K-fold cross-fitting (default: True)",
    )
    parser.add_argument(
        "--no_cross_fit",
        dest="cross_fit",
        action="store_false",
        help="Disable Stage-1 cross-fitting",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="ablation_results.csv",
        help="Output CSV path (default: ablation_results.csv)",
    )
    args = parser.parse_args()

    if "all" in [v.lower() for v in args.variants]:
        variants_to_run = ["A", "B", "C", "D", "E", "F", "G"]
    else:
        variants_to_run = [v.upper() for v in args.variants]

    run_ablation_grid(
        variants=variants_to_run,
        densities=args.densities,
        seeds=args.seeds,
        cross_fit=args.cross_fit,
        checkpoint_csv=args.output,
    )


if __name__ == "__main__":
    main()
