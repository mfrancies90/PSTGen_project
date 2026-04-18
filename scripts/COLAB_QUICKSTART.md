# PST-Gen on Free Colab — Quickstart

Complete instructions to run the full pipeline on Colab Free (T4 GPU, 12h session limit).

## One-time setup

### 1. Create a GitHub repo for the code

Push this `pstgen_project/` folder to a private GitHub repo. You'll pull it into every Colab session.

```bash
# local machine (after reviewing and adjusting)
cd pstgen_project
git init
git add .
git commit -m "Initial clean rewrite"
git remote add origin git@github.com:mariamlabibf/pstgen.git  # or your username
git push -u origin main
```

### 2. Create a Google Drive folder for data + checkpoints

Structure:
```
MyDrive/
└── pstgen_data/
    ├── raw/              ← put AHD.xlsx, SOQAL/Arabic-SQuAD.json, MLQA, etc. here
    ├── processed/        ← output of Phase 1 preprocessing
    ├── synthetic/        ← generated timelines
    └── checkpoints/      ← model weights
```

**Never put code in Drive. Code lives only in GitHub.**

### 3. Set up HuggingFace token

Get a token from https://huggingface.co/settings/tokens and save it in Colab:
- In Colab sidebar → Secrets → add secret `HF_TOKEN`

## Every session: Cell-by-cell Colab notebook

Copy these cells into a new Colab notebook. Save the notebook itself in GitHub so you can reuse it.

### Cell 1 — mount Drive and clone code

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/YOUR_USERNAME/pstgen.git /content/pstgen
%cd /content/pstgen

# Symlink data and checkpoints to Drive
!mkdir -p /content/pstgen/data /content/pstgen/checkpoints
!ln -sf /content/drive/MyDrive/pstgen_data/raw       /content/pstgen/data/raw
!ln -sf /content/drive/MyDrive/pstgen_data/processed /content/pstgen/data/processed
!ln -sf /content/drive/MyDrive/pstgen_data/synthetic /content/pstgen/data/synthetic
!ln -sf /content/drive/MyDrive/pstgen_data/checkpoints /content/pstgen/checkpoints

!ls data/ checkpoints/
```

### Cell 2 — install dependencies

```python
!pip install -q -r requirements.txt
!pip install -q transformers datasets tokenizers

import torch
print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
```

### Cell 3 — Phase 1: generate synthetic timelines (first run only)

```python
# Only run once; the generated JSON is saved to Drive
!python scripts/01_phase1_generate_data.py \
    --config configs/phase1.yaml \
    --output data/synthetic/timelines.json
```

**Expected:** ~30 min on CPU. Output: `data/synthetic/timelines.json` (~90 MB).
You will only run this once; subsequent sessions use the saved file.

### Cell 4 — Phase 2: train the BiLSTM (hero model)

```python
# Auto-resumes if interrupted. Safe to re-run after Colab disconnect.
!python scripts/02_train_bilstm.py \
    --timelines data/synthetic/timelines.json \
    --epochs 20 \
    --batch-size 16 \
    --grad-accum 1 \
    --output checkpoints/bilstm
```

**Expected:** ~6-10 hours on T4 (splits across 1-2 sessions).
Final expected test F1: ~0.936 (matches your original result).

If session disconnects:
- Restart runtime → rerun Cells 1, 2, 4 → training resumes from last epoch.

### Cell 5 — Phase 2: train baselines (parallel to BiLSTM, or later)

```python
# Smaller, faster baselines for comparison
!python scripts/04_train_monobert.py --timelines data/synthetic/timelines.json --epochs 10
!python scripts/05_train_latefusion.py --timelines data/synthetic/timelines.json --epochs 10
!python scripts/03_train_tcdt.py --timelines data/synthetic/timelines.json --epochs 15
!python scripts/06_train_ensemble.py --timelines data/synthetic/timelines.json --epochs 20
```

### Cell 6 — Phase 3: real-data validation

```python
# CARMA: ~15 min
!python scripts/07_eval_carma.py \
    --checkpoint checkpoints/bilstm/best.pt \
    --output results/carma_eval.json

# MentalQA: ~5 min
!python scripts/08_eval_mentalqa.py \
    --checkpoint checkpoints/bilstm/best.pt \
    --output results/mentalqa_eval.json
```

### Cell 7 — backup everything back to Drive

```python
import shutil, os
# Drive is already symlinked, so checkpoints and data/synthetic auto-saved.
# Also back up results/ and history.json:
!cp -r results/ /content/drive/MyDrive/pstgen_data/results/
!cp checkpoints/bilstm/history.json /content/drive/MyDrive/pstgen_data/checkpoints/bilstm_history.json

# Make a zip backup of the current best checkpoint
!zip -r /content/drive/MyDrive/pstgen_data/backup_$(date +%Y%m%d).zip checkpoints/bilstm/best.pt results/
print("✓ Drive backup complete")
```

### Cell 8 — weekly: download a local zip backup too

```python
from google.colab import files
!zip -r /tmp/pstgen_backup.zip checkpoints/ results/ data/synthetic/
files.download('/tmp/pstgen_backup.zip')
```

Store this zip on your Mansoura / El Sewedy / Zewail workstation.
**Never depend on Drive alone again.**

## Troubleshooting

### "CUDA out of memory"
Reduce batch size: `--batch-size 8 --grad-accum 2` (same effective batch size).

### "Session disconnected"
Restart runtime, re-run Cells 1, 2, 4. The trainer picks up at the last saved epoch.

### "Colab says no GPU available"
- Wait an hour (Colab Free rotates GPU access)
- Or: Runtime → Change runtime type → T4 GPU

### "HuggingFace model download slow"
Models cache to `/root/.cache/huggingface/`. On free Colab, that's ephemeral.
Symlink it to Drive once:
```python
!mkdir -p /content/drive/MyDrive/hf_cache
!ln -sf /content/drive/MyDrive/hf_cache /root/.cache/huggingface
```

## Time budget summary (free Colab T4)

| Step | Wall time | Sessions |
|------|-----------|----------|
| Phase 1 generation | ~30 min | 1 |
| BiLSTM training | ~6-10h | 1-2 |
| TCDT training | ~5-8h | 1-2 |
| MonoBERT training | ~3-5h | 1 |
| Late Fusion training | ~2-4h | 1 |
| Ensemble training | ~4-6h | 1 |
| CARMA eval | ~15 min | (shared) |
| MentalQA eval | ~5 min | (shared) |
| **Total** | **~22-34 hours** | **6-8 sessions** |

Realistic calendar time with ~1 session/day: **~2 weeks**.
