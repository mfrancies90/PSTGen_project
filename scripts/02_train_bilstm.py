"""
Train BiLSTM cascade detector on synthetic timelines.

Usage (local):
    python scripts/02_train_bilstm.py --timelines data/synthetic/timelines.json \
        --epochs 20 --batch-size 16 --output checkpoints/bilstm

Usage (Colab): see scripts/COLAB_QUICKSTART.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make `src` importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data.dataset import TimelineDataset, build_dataloaders
from src.models.bilstm import BiLSTMCascadeDetector, BiLSTMConfig
from src.training.trainer import TrainConfig, Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BiLSTM cascade detector")
    p.add_argument("--timelines", type=str, required=True,
                   help="Path to synthetic timelines JSON (from Phase 1)")
    p.add_argument("--tokenizer", type=str, default="aubmindlab/bert-base-arabertv2")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--cascade-weight", type=float, default=1.5)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--output", type=str, default="checkpoints/bilstm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # Seeding
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device}")
    if device.type == "cuda":
        print(f"[env] gpu={torch.cuda.get_device_name(0)}")
        print(f"[env] cuda_memory_gb={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}")

    # Data
    print(f"[data] loading timelines from {args.timelines}")
    ds = TimelineDataset(
        path=args.timelines,
        tokenizer_name=args.tokenizer,
        max_events=20,
        max_tokens_per_event=128,
    )
    print(f"[data] {len(ds)} timelines loaded")
    train_loader, val_loader, test_loader = build_dataloaders(
        ds, batch_size=args.batch_size, seed=args.seed, num_workers=0,
    )
    print(f"[data] train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    # Model
    model_cfg = BiLSTMConfig(
        encoder_name=args.tokenizer,  # same name for tokenizer/encoder
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model = BiLSTMCascadeDetector(model_cfg)
    counts = model.count_parameters()
    print(f"[model] BiLSTM | total={counts['total']:,} trainable={counts['trainable']:,}")

    # Trainer
    tcfg = TrainConfig(
        model_name="bilstm",
        num_epochs=args.epochs,
        learning_rate=args.lr,
        cascade_loss_weight=args.cascade_weight,
        patience=args.patience,
        grad_accum_steps=args.grad_accum,
        mixed_precision=not args.no_amp,
        checkpoint_dir=args.output,
        seed=args.seed,
    )
    trainer = Trainer(model, train_loader, val_loader, tcfg, device=device)

    # Fit (auto-resumes if checkpoint exists)
    print("[train] starting")
    summary = trainer.fit()
    print(f"[train] best val F1: {summary['best_val_f1']:.4f}")

    # Load best and evaluate on test
    best_path = Path(args.output) / "best.pt"
    if best_path.exists():
        payload = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        print(f"[test] loaded best checkpoint (epoch {payload['epoch']+1})")

    print("[test] evaluating on test set")
    test_metrics = trainer.evaluate(test_loader, desc="test")
    test_log = {k: v for k, v in test_metrics.items() if not k.startswith("_")}
    print(f"[test] risk_f1_macro={test_log['risk_f1_macro']:.4f}")
    print(f"[test] cascade_auc={test_log['cascade_auc']:.4f}")
    print(f"[test] cascade_f1={test_log['cascade_f1']:.4f}")
    print(f"[test] risk_accuracy={test_log['risk_accuracy']:.4f}")

    # Save test metrics
    out_path = Path(args.output) / "test_metrics.json"
    with out_path.open("w") as f:
        json.dump(test_log, f, indent=2)
    print(f"[test] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
