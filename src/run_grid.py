import os
import sys
import time
import argparse
import pandas as pd
import numpy as np

# Ensure files directory is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_prep import load_wsdream_raw
from experiment_runner import run_experiment
import configs
from reporting import comprehensive_mae_table

def main():
    parser = argparse.ArgumentParser(description="Run QoS prediction grid sweep.")
    parser.add_argument("--chain_mode", type=str, choices=["pure", "full", "none"], default="pure",
                        help="Chaining architecture mode: 'pure' (Variant D, default), 'full' (legacy Variant C), or 'none' (Variant A)")
    parser.add_argument("--cross_fit", action="store_true", default=True, help="Enable Stage-1 SVD K-fold cross-fitting (default: True)")
    parser.add_argument("--no_cross_fit", dest="cross_fit", action="store_false", help="Disable Stage-1 cross-fitting (use in-sample features)")
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint CSV path")
    parser.add_argument("--densities", type=float, nargs="+", default=configs.DENSITIES, help="List of matrix densities to run")
    parser.add_argument("--seeds", type=int, nargs="+", default=configs.SEEDS, help="List of seeds to run")
    parser.add_argument("--pefgl_seeds", action="store_true", default=False,
                        help="Use the identical 10 PE-FGL seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]")
    args = parser.parse_args()

    if args.pefgl_seeds:
        args.seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

    dataset_dir = os.path.join(os.path.dirname(current_dir), 'dataset')
    if not os.path.exists(dataset_dir):
        dataset_dir = 'dataset'

    print(f"Loading WSDream dataset from {dataset_dir}...", flush=True)
    t0 = time.time()
    X_all, y_all, users_df, services_df = load_wsdream_raw(dataset_dir)
    print(f"Data loaded in {time.time() - t0:.2f}s: {X_all.shape[0]} interactions.", flush=True)

    if args.output is None:
        cf_str = "crossfit" if args.cross_fit else "insample"
        if args.pefgl_seeds:
            checkpoint_csv = os.path.join(current_dir, f'results_variant_{args.chain_mode}_pefgl_seeds.csv')
        else:
            checkpoint_csv = os.path.join(current_dir, f'results_variant_{args.chain_mode}_{cf_str}.csv')
    else:
        checkpoint_csv = args.output

    print(f"Starting grid sweep ({len(args.densities)} densities x {len(args.seeds)} seeds) with chain_mode='{args.chain_mode}', cross_fit={args.cross_fit}...", flush=True)
    print(f"Seeds: {args.seeds}", flush=True)
    print(f"Saving checkpoints to: {checkpoint_csv}", flush=True)

    results_df = run_experiment(
        X_all=X_all,
        y_all=y_all,
        users_df=users_df,
        services_df=services_df,
        densities=args.densities,
        seeds=args.seeds,
        valid_frac=0.05,
        svd_rt_cfg=configs.SVD_RT_CFG,
        svd_tp_cfg=configs.SVD_TP_CFG,
        tp_lgbm_params=configs.TP_LGBM_PARAMS,
        rt_lgbm_params=configs.RT_LGBM_PARAMS,
        tp_te_smoothing=configs.TP_TE_SMOOTHING,
        rt_te_smoothing=configs.RT_TE_SMOOTHING,
        svd_n_starts=5,
        chain_mode=args.chain_mode,
        cross_fit=args.cross_fit,
        cross_fit_k=5,
        cross_fit_n_starts=3,
        run_no_chain_ablation=False,
        checkpoint_path=checkpoint_csv,
    )

    print("\n" + "=" * 60)
    print("GRID SWEEP COMPLETE — SUMMARY TABLES")
    print("=" * 60)
    print("\n1. Final Response Time MAE (Table 4):")
    summary_df = comprehensive_mae_table(results_df)
    print(summary_df.to_string(), flush=True)

    print("\n2. Publication Ready Table (MAE, RMSE, NMAE, Fit-Time):")
    from reporting import publication_summary_table, fit_time_table
    pub_df = publication_summary_table(results_df)
    print(pub_df.to_string(index=False), flush=True)

    print("\n3. Active Fit Time Breakdown (Table 6):")
    time_df = fit_time_table(results_df)
    print(time_df.to_string(), flush=True)

if __name__ == '__main__':
    main()
