<<<<<<< HEAD
# PST-Gen: Privacy-Preserving Synthetic Timeline Generation for Arabic Cross-Domain Cascade Detection

Clean, reproducible reimplementation of the PST-Gen framework and BiLSTM-based cascade detection models for Arabic health-education timeline analysis.

## What this does

1. **Phase 1 — Data:** Loads Arabic health (AHD) and education (SOQAL + MLQA) corpora, applies heuristic risk labeling, augments the education corpus, and generates synthetic timelines using a semi-Markov process calibrated to WHO/UNESCO statistics.

2. **Phase 2 — Models:** Trains BiLSTM (hero model), TCDT, MonoBERT, Late Fusion, and BiLSTM+TCDT ensemble for cross-domain cascade detection.

3. **Phase 3 — Real-data validation:** Evaluates the trained BiLSTM on CARMA (Arabic Reddit mental health) and MentalQA (Arabic medical Q&A) to validate generalization beyond synthetic data.

## Hardware target

Free Colab (T4 GPU, 12-hour sessions). All scripts save checkpoints so you can resume across sessions.

## Expected results (from original runs)

| Model | F1 (macro) | Cascade AUC |
|-------|-----------|-------------|
| **BiLSTM (ours)** | **0.936** | **0.994** |
| Ensemble | 0.756 | 0.949 |
| TCDT | 0.628 | 0.945 |
| Late Fusion | 0.320 | 0.818 |
| MonoBERT | 0.270 | 0.507 |

## Repository structure

```
pstgen_project/
├── src/                      # Library code
│   ├── data/                 # Corpus loading, preprocessing, augmentation
│   ├── synthetic/            # PST-Gen timeline generator
│   ├── models/               # BiLSTM, TCDT, MonoBERT, Late Fusion, Ensemble
│   ├── training/             # Training loops, metrics, callbacks
│   └── evaluation/           # Test set eval + real-data (CARMA/MentalQA) eval
├── scripts/                  # Entry-point scripts (one per experiment)
├── configs/                  # YAML configs (hyperparameters per experiment)
├── data/
│   ├── raw/                  # Downloaded datasets (gitignored)
│   ├── processed/            # Preprocessed texts (gitignored)
│   └── synthetic/            # Generated timelines (gitignored)
├── checkpoints/              # Model weights (gitignored)
├── results/                  # Logs, metrics, figures
└── notebooks/                # Optional Colab runner notebooks
```

## How to run (on free Colab)

See `scripts/COLAB_QUICKSTART.md` for copy-paste Colab cells.

Short version:
```bash
# Phase 1: generate synthetic data (~30 min on CPU)
python scripts/01_phase1_generate_data.py --config configs/phase1.yaml

# Phase 2: train BiLSTM (~10h on T4, resumable)
python scripts/02_train_bilstm.py --config configs/bilstm.yaml

# Phase 2: train other models
python scripts/03_train_tcdt.py --config configs/tcdt.yaml
python scripts/04_train_monobert.py --config configs/monobert.yaml
python scripts/05_train_latefusion.py --config configs/latefusion.yaml
python scripts/06_train_ensemble.py --config configs/ensemble.yaml

# Phase 3: real-data validation
python scripts/07_eval_carma.py --checkpoint checkpoints/bilstm/best.pt
python scripts/08_eval_mentalqa.py --checkpoint checkpoints/bilstm/best.pt
```

## Backup discipline

**Rule 1:** `git push` after every training session.
**Rule 2:** Zip `checkpoints/` + `data/synthetic/` weekly and download locally.
**Rule 3:** Everything in `data/raw/`, `data/processed/`, `data/synthetic/`, `checkpoints/` is gitignored. Code is the source of truth; everything else can be regenerated.

## Citation

(To be added when paper is published.)
=======
# PSTGen_project
>>>>>>> 19a532a430cd376a523a605d15a478472b0f64e2
