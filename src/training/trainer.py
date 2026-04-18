"""
Training loop for cascade detection models.

Designed for **free Colab T4** constraints:
  * Checkpoints every epoch (survives 12-hour session limit)
  * Auto-resume from last checkpoint on restart
  * Mixed precision (fp16) for memory savings
  * Gradient accumulation for effective batch size without OOM

Usage:
    trainer = Trainer(model, train_loader, val_loader, cfg)
    trainer.fit()           # resumes if checkpoint exists
    metrics = trainer.test(test_loader)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainConfig:
    model_name: str = "bilstm"
    num_epochs: int = 20
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    cascade_loss_weight: float = 1.5
    risk_class_weights: tuple[float, float, float] = (0.49, 1.14, 12.02)
    patience: int = 3
    mixed_precision: bool = True
    checkpoint_dir: str = "checkpoints/bilstm"
    log_every: int = 50
    seed: int = 42


class CascadeLoss(nn.Module):
    """Combined risk (weighted CE) + cascade (BCE) loss, respecting event_mask."""

    def __init__(self, risk_class_weights: tuple[float, float, float], cascade_weight: float):
        super().__init__()
        self.risk_weights = torch.tensor(risk_class_weights, dtype=torch.float)
        self.cascade_weight = cascade_weight
        self.risk_ce = nn.CrossEntropyLoss(weight=self.risk_weights, ignore_index=-1)
        self.cascade_bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        risk_logits: torch.Tensor,   # (B, N, 3)
        cascade_logits: torch.Tensor,  # (B, N)
        risk_labels: torch.Tensor,   # (B, N)
        cascade_labels: torch.Tensor,  # (B, N)
        event_mask: torch.Tensor,    # (B, N) bool
    ) -> dict[str, torch.Tensor]:
        # Move weights to same device as inputs
        if self.risk_ce.weight.device != risk_logits.device:
            self.risk_ce.weight = self.risk_ce.weight.to(risk_logits.device)

        # Risk loss (CE with ignore_index handles padding)
        B, N, C = risk_logits.shape
        risk_loss = self.risk_ce(risk_logits.reshape(-1, C), risk_labels.reshape(-1))

        # Cascade loss (BCE, mask-averaged)
        cascade_elt = self.cascade_bce(cascade_logits, cascade_labels)
        mask_f = event_mask.float()
        cascade_loss = (cascade_elt * mask_f).sum() / mask_f.sum().clamp(min=1.0)

        total = risk_loss + self.cascade_weight * cascade_loss
        return {"total": total, "risk": risk_loss, "cascade": cascade_loss}


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: TrainConfig,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.loss_fn = CascadeLoss(cfg.risk_class_weights, cfg.cascade_loss_weight)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optim = AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        total_steps = len(train_loader) * cfg.num_epochs // max(cfg.grad_accum_steps, 1)
        self.sched = CosineAnnealingLR(self.optim, T_max=total_steps)

        self.scaler = GradScaler(enabled=cfg.mixed_precision and self.device.type == "cuda")

        self.ckpt_dir = Path(cfg.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.start_epoch = 0
        self.best_val_f1 = -1.0
        self.patience_counter = 0
        self.history: list[dict] = []

    # ---------------------------- checkpointing ---------------------------
    def _ckpt_path(self, name: str) -> Path:
        return self.ckpt_dir / f"{name}.pt"

    def save_checkpoint(self, name: str, epoch: int, extra: Optional[dict] = None):
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optim_state_dict": self.optim.state_dict(),
            "sched_state_dict": self.sched.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_f1": self.best_val_f1,
            "history": self.history,
            "config": asdict(self.cfg),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, self._ckpt_path(name))

    def maybe_resume(self) -> bool:
        last = self._ckpt_path("last")
        if not last.exists():
            return False
        print(f"[resume] loading {last}")
        payload = torch.load(last, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        self.optim.load_state_dict(payload["optim_state_dict"])
        self.sched.load_state_dict(payload["sched_state_dict"])
        self.scaler.load_state_dict(payload["scaler_state_dict"])
        self.start_epoch = payload["epoch"] + 1
        self.best_val_f1 = payload["best_val_f1"]
        self.history = payload["history"]
        print(f"[resume] will continue from epoch {self.start_epoch}, best F1 so far {self.best_val_f1:.4f}")
        return True

    # ------------------------------ training ------------------------------
    def _step(self, batch: dict, train: bool) -> dict:
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

        ctx = autocast(enabled=self.cfg.mixed_precision and self.device.type == "cuda")
        with ctx:
            out = self.model(**batch)
            losses = self.loss_fn(
                risk_logits=out["risk_logits"],
                cascade_logits=out["cascade_logits"],
                risk_labels=batch["risk_labels"],
                cascade_labels=batch["cascade_labels"],
                event_mask=batch["event_mask"],
            )

        return {"losses": losses, "out": out, "batch": batch}

    def train_one_epoch(self, epoch: int) -> dict:
        self.model.train()
        # keep encoder in eval mode if frozen
        if hasattr(self.model, "cfg") and getattr(self.model.cfg, "freeze_encoder", False):
            if hasattr(self.model, "encoder"):
                self.model.encoder.eval()

        running = {"total": 0.0, "risk": 0.0, "cascade": 0.0, "n": 0}
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.cfg.num_epochs}")
        self.optim.zero_grad(set_to_none=True)

        for step, batch in enumerate(pbar):
            result = self._step(batch, train=True)
            total = result["losses"]["total"] / self.cfg.grad_accum_steps

            self.scaler.scale(total).backward()

            if (step + 1) % self.cfg.grad_accum_steps == 0:
                self.scaler.unscale_(self.optim)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optim)
                self.scaler.update()
                self.sched.step()
                self.optim.zero_grad(set_to_none=True)

            for k in ("total", "risk", "cascade"):
                running[k] += result["losses"][k].item()
            running["n"] += 1
            if step % self.cfg.log_every == 0:
                pbar.set_postfix(
                    loss=running["total"] / max(running["n"], 1),
                    risk=running["risk"] / max(running["n"], 1),
                    cascade=running["cascade"] / max(running["n"], 1),
                )

        return {k: running[k] / max(running["n"], 1) for k in ("total", "risk", "cascade")}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, desc: str = "val") -> dict:
        self.model.eval()
        all_risk_pred, all_risk_true = [], []
        all_cascade_prob, all_cascade_true = [], []
        all_mask = []
        running_loss = {"total": 0.0, "risk": 0.0, "cascade": 0.0, "n": 0}

        for batch in tqdm(loader, desc=desc):
            r = self._step(batch, train=False)
            for k in ("total", "risk", "cascade"):
                running_loss[k] += r["losses"][k].item()
            running_loss["n"] += 1

            risk_pred = r["out"]["risk_logits"].argmax(-1).cpu().numpy()
            cascade_prob = torch.sigmoid(r["out"]["cascade_logits"]).cpu().numpy()
            mask = r["batch"]["event_mask"].cpu().numpy().astype(bool)
            risk_true = r["batch"]["risk_labels"].cpu().numpy()
            cascade_true = r["batch"]["cascade_labels"].cpu().numpy()

            all_risk_pred.append(risk_pred)
            all_risk_true.append(risk_true)
            all_cascade_prob.append(cascade_prob)
            all_cascade_true.append(cascade_true)
            all_mask.append(mask)

        mask = np.concatenate([m.ravel() for m in all_mask])
        risk_pred = np.concatenate([a.ravel() for a in all_risk_pred])[mask]
        risk_true = np.concatenate([a.ravel() for a in all_risk_true])[mask]
        cascade_prob = np.concatenate([a.ravel() for a in all_cascade_prob])[mask]
        cascade_true = np.concatenate([a.ravel() for a in all_cascade_true])[mask]

        # Metrics
        risk_f1_macro = f1_score(risk_true, risk_pred, average="macro", zero_division=0)
        risk_f1_weighted = f1_score(risk_true, risk_pred, average="weighted", zero_division=0)
        risk_acc = accuracy_score(risk_true, risk_pred)

        try:
            cascade_auc = roc_auc_score(cascade_true, cascade_prob)
        except ValueError:
            cascade_auc = float("nan")
        cascade_pred = (cascade_prob >= 0.5).astype(int)
        cascade_f1 = f1_score(cascade_true, cascade_pred, zero_division=0)

        return {
            "loss_total": running_loss["total"] / max(running_loss["n"], 1),
            "loss_risk": running_loss["risk"] / max(running_loss["n"], 1),
            "loss_cascade": running_loss["cascade"] / max(running_loss["n"], 1),
            "risk_f1_macro": float(risk_f1_macro),
            "risk_f1_weighted": float(risk_f1_weighted),
            "risk_accuracy": float(risk_acc),
            "cascade_auc": float(cascade_auc),
            "cascade_f1": float(cascade_f1),
            # Keep arrays for later analysis
            "_risk_pred": risk_pred,
            "_risk_true": risk_true,
            "_cascade_prob": cascade_prob,
            "_cascade_true": cascade_true,
        }

    def fit(self) -> dict:
        self.maybe_resume()
        for epoch in range(self.start_epoch, self.cfg.num_epochs):
            t0 = time.time()
            train_stats = self.train_one_epoch(epoch)
            val_stats = self.evaluate(self.val_loader, desc="val")
            elapsed = time.time() - t0

            # Strip huge arrays before logging
            val_log = {k: v for k, v in val_stats.items() if not k.startswith("_")}
            entry = {
                "epoch": epoch,
                "train": train_stats,
                "val": val_log,
                "elapsed_sec": elapsed,
            }
            self.history.append(entry)
            print(f"[epoch {epoch+1}] train_loss={train_stats['total']:.4f} "
                  f"val_f1={val_stats['risk_f1_macro']:.4f} "
                  f"val_cascade_auc={val_stats['cascade_auc']:.4f} "
                  f"({elapsed/60:.1f} min)")

            # Always save "last" (for resume)
            self.save_checkpoint("last", epoch)

            # Save "best" on improvement
            if val_stats["risk_f1_macro"] > self.best_val_f1:
                self.best_val_f1 = val_stats["risk_f1_macro"]
                self.save_checkpoint("best", epoch)
                self.patience_counter = 0
                print(f"  ✓ new best F1={self.best_val_f1:.4f} saved")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.cfg.patience:
                    print(f"  early stop after {self.patience_counter} bad epochs")
                    break

            # Persist history as JSON too (lightweight)
            with open(self.ckpt_dir / "history.json", "w") as f:
                json.dump(self.history, f, indent=2)

        return {"best_val_f1": self.best_val_f1, "history": self.history}


if __name__ == "__main__":
    print("Trainer module ready.")
