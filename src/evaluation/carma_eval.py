"""
Real-data evaluation: CARMA (Arabic Reddit mental health corpus).

CARMA is the first large-scale automatically-annotated Arabic mental health
dataset, released November 2025. Six condition classes (Anxiety, Autism,
Depression, etc.) + control. Reference: Mankarious et al., arXiv:2511.03102.

This module:
  1. Loads CARMA from HuggingFace
  2. Maps CARMA's multi-class conditions to our 2-class HealthConcern / NoRisk
     schema so we can reuse the trained BiLSTM without retraining
  3. Runs BiLSTM in "single-event per timeline" mode (each CARMA post =
     a 1-event timeline)
  4. Reports overall F1, per-dialect F1 (where metadata exists), and a
     direct comparison against the synthetic benchmark

Purpose
-------
Address the #1 Q1 reviewer concern ("is your synthetic validation reflective
of real Arabic mental health text?") without any retraining. If our BiLSTM
achieves reasonable F1 on CARMA, that validates the synthetic pipeline.
Honest reporting is essential — we report whatever we get.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm
from transformers import AutoTokenizer


# Mapping from CARMA condition labels -> our 2-class HealthConcern schema
# Anything health-related = HealthConcern (1); "control" / "other" = NoRisk (0)
CARMA_TO_RISK = {
    "anxiety": 1,
    "depression": 1,
    "autism": 1,      # neurodevelopmental → HealthConcern
    "bipolar": 1,
    "ocd": 1,
    "ptsd": 1,
    "schizophrenia": 1,
    "adhd": 1,
    "control": 0,
    "normal": 0,
}


def load_carma(cache_dir: Optional[str] = None, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Load CARMA dataset from HuggingFace.

    Returns a DataFrame with columns: text, condition, risk_label (0/1), dialect.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("pip install datasets") from e

    # CARMA is hosted at huggingface.co/datasets/fibonacci-2/CARMA
    # (Author's GitHub links to this HF repo; verify current path at load time)
    try:
        ds = load_dataset("fibonacci-2/CARMA", cache_dir=cache_dir)
    except Exception:
        # Alternate discovered paths — if the authors restructure the repo
        # we can also accept a local JSONL dump
        raise RuntimeError(
            "Could not load 'fibonacci-2/CARMA' from HuggingFace. "
            "Check https://github.com/fibonacci-2/CARMA for current HF path, "
            "or download locally and load via pandas."
        )

    # Flatten to a single DataFrame — structure will be `train`/`test` or similar
    dfs = []
    for split_name, split in ds.items():
        df = split.to_pandas()
        df["split"] = split_name
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)

    # Normalize column names (CARMA uses 'condition' typically)
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("condition", "label", "class"):
            col_map[c] = "condition"
        elif cl in ("text", "post", "body", "content"):
            col_map[c] = "text"
        elif cl in ("dialect", "region"):
            col_map[c] = "dialect"
    df = df.rename(columns=col_map)

    if "text" not in df.columns or "condition" not in df.columns:
        raise ValueError(f"CARMA columns after renaming: {df.columns.tolist()}. Need text + condition.")

    # Map condition → risk label
    df["condition_norm"] = df["condition"].astype(str).str.lower().str.strip()
    df["risk_label"] = df["condition_norm"].map(CARMA_TO_RISK)
    # Drop anything we don't recognize (rare; logged)
    n_before = len(df)
    df = df.dropna(subset=["risk_label"]).copy()
    df["risk_label"] = df["risk_label"].astype(int)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"[carma] dropped {n_dropped} rows with unrecognized condition labels")

    if "dialect" not in df.columns:
        df["dialect"] = "unknown"

    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    print(f"[carma] loaded {len(df)} samples; class balance: {df['risk_label'].value_counts().to_dict()}")
    return df


@torch.no_grad()
def evaluate_on_carma(
    model,
    df: pd.DataFrame,
    tokenizer_name: str = "aubmindlab/bert-base-arabertv2",
    device: Optional[torch.device] = None,
    batch_size: int = 16,
    max_tokens: int = 128,
    max_events: int = 20,
) -> dict:
    """Evaluate the BiLSTM on CARMA posts, one post per 1-event timeline.

    We treat each CARMA post as a single-event timeline (padded to max_events).
    Only the risk head is evaluated; cascade head is ignored (cascades are not
    defined for single-post classification).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    tok = AutoTokenizer.from_pretrained(tokenizer_name)

    # Turn each post into a (max_events, max_tokens) tensor with event 0 = post, rest = padding
    texts = df["text"].fillna("").astype(str).tolist()
    risk_true = df["risk_label"].to_numpy()
    dialects = df["dialect"].astype(str).tolist()

    # Tokenize in one shot (we only ever populate event 0)
    enc = tok(texts, padding="max_length", truncation=True, max_length=max_tokens, return_tensors="pt")

    # Build (N, max_events, max_tokens) by putting real tokens at event 0
    N = len(texts)
    input_ids = torch.zeros(N, max_events, max_tokens, dtype=torch.long)
    attention_mask = torch.zeros(N, max_events, max_tokens, dtype=torch.long)
    input_ids[:, 0, :] = enc["input_ids"]
    attention_mask[:, 0, :] = enc["attention_mask"]

    # Map our 3-class risk (NoRisk=0, HealthConcern=1, EduDisengage=2) to 2-class:
    # we predict HealthConcern if the max-prob class is 1; otherwise NoRisk
    preds = np.zeros(N, dtype=int)
    probs_hc = np.zeros(N, dtype=float)

    for i in tqdm(range(0, N, batch_size), desc="carma eval"):
        ids = input_ids[i : i + batch_size].to(device)
        mask = attention_mask[i : i + batch_size].to(device)
        out = model(input_ids=ids, attention_mask=mask)
        # risk_logits: (batch, max_events, 3) — take event 0 only
        logits_e0 = out["risk_logits"][:, 0, :]  # (batch, 3)
        p = torch.softmax(logits_e0, dim=-1).cpu().numpy()
        # Collapse to 2-class: HealthConcern iff argmax == 1
        preds[i : i + batch_size] = (p.argmax(-1) == 1).astype(int)
        probs_hc[i : i + batch_size] = p[:, 1]

    # Overall metrics
    f1_macro = f1_score(risk_true, preds, average="macro", zero_division=0)
    f1_bin = f1_score(risk_true, preds, pos_label=1, zero_division=0)
    acc = accuracy_score(risk_true, preds)
    cm = confusion_matrix(risk_true, preds).tolist()

    # Per-dialect metrics (if metadata available)
    per_dialect = {}
    dialect_series = pd.Series(dialects)
    for d in dialect_series.unique():
        if d == "unknown" or pd.isna(d):
            continue
        idx = (dialect_series == d).to_numpy()
        if idx.sum() < 30:
            continue  # too few samples for reliable F1
        per_dialect[d] = {
            "n": int(idx.sum()),
            "f1_macro": float(f1_score(risk_true[idx], preds[idx], average="macro", zero_division=0)),
            "f1_healthconcern": float(f1_score(risk_true[idx], preds[idx], pos_label=1, zero_division=0)),
            "accuracy": float(accuracy_score(risk_true[idx], preds[idx])),
        }

    report = classification_report(risk_true, preds, target_names=["NoRisk", "HealthConcern"],
                                    digits=4, zero_division=0)

    return {
        "n_samples": int(N),
        "overall": {
            "f1_macro": float(f1_macro),
            "f1_healthconcern": float(f1_bin),
            "accuracy": float(acc),
            "confusion_matrix": cm,
        },
        "per_dialect": per_dialect,
        "classification_report": report,
        "predictions": preds.tolist(),
        "probs": probs_hc.tolist(),
    }


def save_results(results: dict, out_path: str | Path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Don't dump huge arrays into "summary" JSON; keep predictions separate
    summary = {k: v for k, v in results.items() if k not in ("predictions", "probs")}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    # Predictions separately
    pred_path = out_path.with_suffix(".predictions.json")
    with pred_path.open("w", encoding="utf-8") as f:
        json.dump({"predictions": results["predictions"], "probs": results["probs"]}, f)
    print(f"[carma] results saved: {out_path}")
    print(f"[carma] predictions saved: {pred_path}")


if __name__ == "__main__":
    print("CARMA evaluator module ready. Run scripts/07_eval_carma.py to execute.")
