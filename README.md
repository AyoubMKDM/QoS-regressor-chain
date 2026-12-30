# SVD–LightGBM Regressor Chain for QoS Prediction

[![Paper](https://img.shields.io/badge/Paper-JJCIT-blue)](https://jjcit.org/paper/311/PRECISION-AT-THE-EDGE-COMBATING-STOCHASTIC-SPARSITY-VIA-CORRELATION-AWARE-QOS-PREDICTION)
[![DOI](https://img.shields.io/badge/DOI-10.5455%2Fjjcit.71--1784393423-blue)](https://doi.org/10.5455/jjcit.71-1784393423)
[![License](https://img.shields.io/badge/Code-BSD%203--Clause-green)](LICENSE)
[![Code DOI](https://img.shields.io/badge/Code%20DOI-10.5281%2Fzenodo.25795877-blue)](https://doi.org/10.5281/zenodo.25795877)

Official code for:

> **Precision at the Edge: Combating Stochastic Sparsity via Correlation-Aware QoS Prediction**
> Ayoub Mokeddem, Saber Benharzallah, Chafik Arar, Tahar Dilekh
> *Jordanian Journal of Computers and Information Technology (JJCIT)*, vol. 12, no. 4, pp. 507–522, December 2026.
> **[Read the open-access article on the JJCIT website](https://jjcit.org/paper/311/PRECISION-AT-THE-EDGE-COMBATING-STOCHASTIC-SPARSITY-VIA-CORRELATION-AWARE-QOS-PREDICTION)**


The method predicts the **response time (RT)** and **throughput (TP)** of web
services when only a small fraction of user–service measurements are observed.
It works in two stages:

1. **Stage 1: latent features.** A FunkSVD model (L1 loss, L2 regularisation,
   bold-driver learning rate, best of several random starts) is fitted to each of
   the RT and TP matrices. To avoid leakage, the training-set latent features are
   *cross-fitted* (K = 5).
2. **Stage 2: chained gradient boosting.** A LightGBM model (`regression_l1`)
   first predicts TP. Its out-of-fold predictions (7 folds) are then passed as an
   input feature to a second LightGBM model that predicts RT. Both models also use
   user and service metadata (ordinal and target encoding, TF-IDF on the WSDL
   address, numeric features) and the Stage-1 outputs.

> **Note:** in the released configuration (`--chain_mode pure`), the RT model uses
> metadata, RT-side SVD features and the chained TP prediction. TP-side SVD features
> reach it only through that prediction, not as direct inputs as the paper describes.
---

## Repository structure

```
.
├── README.md
├── requirements.txt
├── dataset/                  # put the WS-DREAM files here (not tracked)
└── src/
    ├── FunkSVD.py            # FunkSVD model (L1 loss, bold-driver LR, numba)
    ├── data_prep.py          # loading WS-DREAM, feature frame, train/valid split
    ├── svd_stage.py          # Stage 1: multi-start SVD + K-fold cross-fitting
    ├── chain_stage.py        # Stage 2: LightGBM models, OOF TP→RT chaining
    ├── experiment_runner.py  # one density/seed cell + full sweep with checkpointing
    ├── configs.py            # all hyperparameters, densities, seeds
    ├── reporting.py          # summary tables (MAE / RMSE / fit time)
    ├── run_grid.py           # main experiment (density × seed sweep)
    ├── ablation_suite.py     # definitions of ablation Variants A–G
    ├── run_ablation_grid.py  # runs the ablation variants
    ├── run_ablation_D_and_G.py  # paired test: real vs shuffled chained TP
    ├── tune_lgbm_rt.py       # Optuna tuning of the RT LightGBM model
    ├── tune_lgbm_tp.py       # Optuna tuning of the TP LightGBM model
    └── tune_svd_tp.py        # Optuna tuning of the TP SVD (optional)
```

All scripts import each other by module name. **Run them from inside `src/`**.
They look for the data in `../dataset/` first and fall back to `./dataset/`.

---

## Installation

Tested with Python 3.9.

```bash
git clone https://github.com/AyoubMKDM/QoS-regressor-chain.git
cd QoS-regressor-chain
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Main dependencies: LightGBM 4.6.0, scikit-learn 1.5, Optuna 4.6.0,
category_encoders 2.x, numpy, pandas, numba, scipy, haversine.

---

## Dataset

The experiments use **WS-DREAM dataset #1** (339 users × 5,825 services, RT and TP
matrices). Download it from the official repository:

<https://github.com/wsdream/wsdream-dataset> (folder `dataset1`)

Or download it automatically:

```bash
cd dataset
python download_dataset.py
```

Place these four files in `dataset/`:

```
dataset/
├── rtMatrix.txt
├── tpMatrix.txt
├── userlist.txt
└── wslist.txt
```

Only (user, service) pairs observed in **both** matrices are used (entries of
`-1` are treated as missing).

---

## Evaluation protocol

For each matrix density *d* ∈ {1, 2, 3, 4, 5, 10, 15, 20}% and each random seed:

- a fraction *d* of the observed interactions is sampled as the training set, and
  **all remaining interactions form the test set**;
- 5% of the training set is held out as a validation set (early stopping);
- MAE and RMSE are reported on the test set for RT and TP, averaged over seeds.

---

## Reproducing the results

All commands are run from `src/`.

### Main results (proposed model)

```bash
python run_grid.py --chain_mode pure --pefgl_seeds
```

This runs 8 densities × 10 seeds (42–51) and writes
`results_variant_pure_pefgl_seeds.csv`. Finished cells are saved as they
complete, so an interrupted run resumes where it stopped. A single cell at 20%
density can take up to about 30 minutes.

Useful options:

| Option | Meaning |
|---|---|
| `--chain_mode {pure,full,none}` | `pure` = proposed model (Variant D), `full` = Variant C, `none` = no chaining (Variant A) |
| `--no_cross_fit` | use in-sample Stage-1 features instead of cross-fitted ones |
| `--densities 0.01 0.05` | run only some densities |
| `--seeds 0 1 2` | custom seeds (default in `configs.py`: 0–9) |
| `--pefgl_seeds` | use seeds 42–51 (used for the comparison in the paper) |
| `--output file.csv` | custom output path |

Quick check (one density, one seed):

```bash
python run_grid.py --densities 0.01 --seeds 1
```

### Ablation study (Variants A–G)

| Variant | Description |
|---|---|
| A | RT only, no chaining |
| B | RT + TP latent features, no chaining |
| C | Full TP → RT chain |
| D | Pure TP → RT chain (**proposed**) |
| E | RT predicted from the TP channel only |
| F | Reverse chain (RT → TP) |
| G | Same as D, but the chained TP prediction is randomly shuffled (control) |

```bash
python run_ablation_grid.py                       # all variants, all densities, seeds 0–9
python run_ablation_grid.py --variants C D --densities 0.05 0.20
python run_ablation_D_and_G.py                    # paired D vs G test (densities 1/5/10/20%, seeds 0–2)
```

### Hyperparameter tuning (optional)

The tuned values are already set in `configs.py`. To re-run the search:

```bash
python tune_lgbm_tp.py --trials 40 --frac 0.05 --seed 0
python tune_lgbm_rt.py --trials 40 --frac 0.05 --seed 0
```

Each script writes its best parameters to a JSON file (`best_tp_params.json`,
`best_rt_params.json`). Copy them into `configs.py` to use them.

---

## Results

Test MAE for response time, mean over 10 seeds (42–51), `--chain_mode pure`:

| Density | 1% | 2% | 3% | 4% | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|---|---|
| RT MAE | 0.5496 | 0.4604 | 0.4079 | 0.3780 | 0.3610 | 0.3283 | 0.3144 | 0.3078 |

See the paper for TP results, RMSE, fit times and the comparison with baselines.

---

## Citation

If you use this code, please cite the paper:

```bibtex
@ARTICLE{chain_wsdream,
   author={Mokeddem, Ayoub and Benharzallah, Saber and Arar, Chafik and Dilekh, Tahar},
   journal={Jordanian Journal of Computers and Information Technology (JJCIT)},
   title={PRECISION AT THE EDGE: COMBATING STOCHASTIC SPARSITY VIA CORRELATION-AWARE QOS PREDICTION}, 
   volume={12},
   number={4},
   pages={507 - 522},
   doi={10.5455/jjcit.71-1784393423},
   year={2026}
}
```

To cite the code itself:

```bibtex
@software{mokeddem_chain_code,
  author    = {Mokeddem, Ayoub},
  title     = {{SVD-LightGBM} Regressor Chain for {QoS} Prediction},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25795878}
}
```

If you use the dataset, please also cite WS-DREAM:

> Z. Zheng, Y. Zhang, M. R. Lyu, "Investigating QoS of Real-World Web Services,"
> *IEEE Transactions on Services Computing*, 7(1), 2014.

---

## License

This project is licensed under the BSD 3-Clause License. See [LICENSE](LICENSE).
The WS-DREAM dataset is not included and is distributed under its own terms.
