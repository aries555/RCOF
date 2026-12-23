# RCOF: A Rarity- and Confidence-Guided Oversampling Framework for Imbalanced Multi-view Clustering

Official PyTorch implementation of **A Rarity- and Confidence-Guided Oversampling Framework for Imbalanced Multi-view Clustering (RCOF)**.

<p align="center">
  <img src="assets/framework.png" alt="RCOF Framework Architecture" width="100%">
</p>

## Overview

Prevailing deep multi-view clustering (MVC) methods implicitly assume balanced cluster distributions. Under severe class imbalance, uniform cluster-size regularization triggers prior–regularization conflict, causing majority clusters to absorb minority clusters and degrading cross-view semantic consistency.

**RCOF** addresses class-imbalanced multi-view clustering in a fully unsupervised manner through three sequential stages:

1. **Stage 1 — Unbiased Pre-Training & Evidential Fusion**: Learns preliminary multi-view representations via view-specific autoencoders and positive-pair cross-view alignment without uniform cluster-size priors, then equips each view with a Subjective Logic evidential clustering head to estimate dynamic cluster rarity, view-specific confidence, and multi-view conflict.
2. **Stage 2 — Rarity- & Confidence-Guided Oversampling**: Filters noisy boundary pseudo-labels via conflict-discounted core selection, samples structurally sparse minority anchors, estimates rarity-modulated confidence risk, and draws a shared consensus Dirichlet weight vector to synchronously synthesize manifold-consistent minority samples across all views in their native feature spaces.
3. **Stage 3 — Balanced Training & Transductive Inference**: Jointly optimizes all network parameters on the rebalanced multi-view dataset via belief-level cross-view contrast and reliability-weighted self-training (**Phase A**), then discards all synthetic instances and executes strictly transductive forward inference on the original real observations (**Phase B**).

## Repository Structure

```text
RCOF/
├── assets/
│   └── framework.png      # Overall architecture diagram of RCOF
├── data/
│   └── .gitkeep           # Place multi-view .mat datasets here
├── config.py              # Default hyperparameters and per-dataset presets
├── datasets.py            # Multi-view .mat loader (v5 & v7.3) and view-aligned imbalanced split generator
├── models.py              # View encoders/decoders, evidential heads, and rarity/confidence view fusion
├── losses.py              # Dynamic rarity, rarity-relaxed EDL loss, Degree of Conflict, belief contrast, and self-training
├── oversampling.py        # Core Stage 2 rarity- and confidence-guided cross-view synchronous oversampling
├── train.py               # End-to-end 3-stage RCOF training and transductive inference pipeline
├── metrics.py             # Hungarian-aligned evaluation metrics (ACC, NMI, PUR, ARI, Macro-F1, BalAcc)
├── main.py                # Command-line entry point
├── requirements.txt       # Python package dependencies
└── README.md
```

## Requirements

- Python >= 3.9
- PyTorch >= 2.0 (CUDA recommended for large benchmarks)

Install the required packages via:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Place the multi-view `.mat` benchmark datasets inside the `./data/` directory (both MATLAB v5 and v7.3 HDF5 formats are automatically supported by `datasets.py`):

| Dataset | Filename | Samples | Views | Clusters | Feature Dimensions |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **HandWritten** | `handwritten.mat` | 2,000 | 6 | 10 | 240, 76, 216, 47, 64, 6 |
| **Fashion** | `Fashion.mat` | 10,000 | 3 | 10 | 784, 784, 784 |
| **Hdigit** | `Hdigit.mat` | 10,000 | 2 | 10 | 784, 256 |
| **Scene15** | `Scene15.mat` | 4,485 | 3 | 15 | 20, 59, 40 |

> Note: Large `.mat` files are excluded from version control via `.gitignore`.

## Quick Start

Run RCOF on a single dataset with a specified imbalance ratio $R = n_{\min} / n_{\max}$ (e.g., `0.05`, `0.1`, `0.3`, `0.7`):

```bash
# HandWritten under severe imbalance (R = 0.1)
python main.py --dataset handwritten.mat --imbalance-ratio 0.1 --device cuda:0

# Extreme imbalance (R = 0.05) on Hdigit
python main.py --dataset Hdigit.mat --imbalance-ratio 0.05 --device cuda:0

# Run across all .mat datasets in ./data/ and export metrics to CSV
python main.py --dataset all --imbalance-ratio 0.1 --save-csv results.csv
```

To customize the unified objective trade-off weights $(\lambda_1, \lambda_2)$ or core oversampling parameters $(k_{\text{nn}}, \kappa, \rho_c)$:

```bash
python main.py \
  --dataset Scene15.mat \
  --imbalance-ratio 0.1 \
  --lambda1 0.001 \
  --lambda2 0.1 \
  --k-neighbors 5 \
  --dirichlet-kappa 25 \
  --core-ratio 0.80
```

## Key Hyperparameters

| Argument | Paper Symbol | Default | Description |
| :--- | :---: | :---: | :--- |
| `--imbalance-ratio` | $R$ | `0.1` | Imbalance retention ratio $n_{\min} / n_{\max}$ |
| `--lambda1` | $\lambda_1$ | dataset preset | Cross-view consistency weight ($\mathcal{L}_{\text{INS}} + \mathcal{L}_{\text{CLU}}$) |
| `--lambda2` | $\lambda_2$ | dataset preset | Evidential calibration & self-training weight ($\mathcal{L}_{\text{EDL}} + \mathcal{L}_{\text{DC}} + \mathcal{L}_{\text{ST}}$) |
| `--k-neighbors` | $k_{\text{nn}}$ | `5` | Core neighborhood size for structural rarity & interpolation |
| `--dirichlet-kappa` | $\kappa$ | `25.0` | Concentration parameter for consensus Dirichlet sampling |
| `--core-ratio` | $\rho_c$ | `0.80` | Top-scoring fraction retained during conflict-discounted core filtering |
| `--rarity-tau` | $\tau$ | `0.3` | Rarity-aware cluster re-weighting smoothing exponent |
| `--kl-relax` | $\gamma$ | `0.5` | Rarity-proportional KL relaxation strength |
| `--rarity-eta` | $\eta$ | `0.5` | Confidence-deficit attenuation factor for rare clusters |

## Benchmark Results (Paper Summary)

Clustering performance (**ACC / NMI / PUR**, %) across four multi-view benchmarks under diverse imbalance ratios:

| Imbalance Ratio | HandWritten | Fashion | Hdigit | Scene15 |
| :---: | :---: | :---: | :---: | :---: |
| **$R = 0.05$** | 86.86 / 89.26 / 95.90 | 92.50 / 93.31 / 93.50 | 99.22 / 97.70 / 99.22 | 37.96 / 42.30 / 49.87 |
| **$R = 0.1$** | 94.00 / 91.89 / 95.91 | 94.33 / 95.57 / 94.33 | 99.40 / 98.18 / 99.40 | 39.01 / 40.83 / 47.86 |
| **$R = 0.3$** | 98.08 / 95.53 / 98.08 | 98.92 / 97.52 / 98.92 | 99.51 / 98.47 / 99.51 | 40.37 / 41.29 / 42.56 |
| **$R = 0.7$** | 97.71 / 94.79 / 97.71 | 98.92 / 97.47 / 98.92 | 99.59 / 98.76 / 99.59 | 41.48 / 44.24 / 46.39 |

## Citation

If you find this repository helpful in your research, please consider citing our paper:

```bibtex
@article{hou2026rcof,
  title   = {A Rarity- and Confidence-Guided Oversampling Framework for Imbalanced Multi-view Clustering},
  author  = {Hou, Shudong and Cheng, Xiaopeng and Ma, Jiacheng and Chen, Feng},
  journal = {Pattern Analysis and Applications},
  year    = {2026}
}
```
