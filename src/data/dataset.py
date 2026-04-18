"""
PyTorch Dataset and DataLoader construction for synthetic timelines.

Loads the JSON produced by src/synthetic/timeline_generator.py and exposes
it as (input_ids, attention_mask, domains, risk_labels, cascade_labels).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

# Risk label vocabulary (fixed)
RISK_LABELS = {"NoRisk": 0, "HealthConcern": 1, "EduDisengage": 2}
RISK_INVERSE = {v: k for k, v in RISK_LABELS.items()}

# Domain vocabulary (fixed)
DOMAIN_LABELS = {"Health": 0, "Education": 1}


class TimelineDataset(Dataset):
    """One sample = one synthetic timeline of N events.

    JSON structure expected (one per timeline):
        {
          "citizen_id": "citizen_000000",
          "events": [
            {"text": "...", "domain": "Health",    "risk_label": "NoRisk",       "cascade": 0},
            {"text": "...", "domain": "Education", "risk_label": "HealthConcern","cascade": 1},
            ...
          ]
        }
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer_name: str = "aubmindlab/bert-base-arabertv2",
        max_events: int = 20,
        max_tokens_per_event: int = 128,
    ):
        self.path = Path(path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_events = max_events
        self.max_tokens_per_event = max_tokens_per_event

        with self.path.open("r", encoding="utf-8") as f:
            self.timelines = json.load(f)

        # Basic validation
        if not isinstance(self.timelines, list) or not self.timelines:
            raise ValueError(f"Empty or malformed timeline file: {self.path}")

    def __len__(self) -> int:
        return len(self.timelines)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        timeline = self.timelines[idx]
        events = timeline["events"][: self.max_events]
        n_events = len(events)

        # Tokenize each event individually
        texts = [e["text"] for e in events]
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_tokens_per_event,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]            # (n_events, max_tokens)
        attention_mask = enc["attention_mask"]  # (n_events, max_tokens)

        # Pad timeline to max_events if shorter
        if n_events < self.max_events:
            pad_n = self.max_events - n_events
            input_ids = torch.cat(
                [input_ids, torch.zeros(pad_n, self.max_tokens_per_event, dtype=torch.long)]
            )
            attention_mask = torch.cat(
                [attention_mask, torch.zeros(pad_n, self.max_tokens_per_event, dtype=torch.long)]
            )

        # Labels
        domains = torch.full((self.max_events,), -1, dtype=torch.long)
        risk_labels = torch.full((self.max_events,), -1, dtype=torch.long)
        cascade_labels = torch.zeros(self.max_events, dtype=torch.float)
        event_mask = torch.zeros(self.max_events, dtype=torch.bool)

        for i, e in enumerate(events):
            domains[i] = DOMAIN_LABELS.get(e.get("domain", "Health"), 0)
            risk_labels[i] = RISK_LABELS.get(e.get("risk_label", "NoRisk"), 0)
            cascade_labels[i] = float(e.get("cascade", 0))
            event_mask[i] = True

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "domains": domains,
            "risk_labels": risk_labels,
            "cascade_labels": cascade_labels,
            "event_mask": event_mask,
            "citizen_id": timeline.get("citizen_id", f"timeline_{idx:06d}"),
        }


def collate_fn(batch: Sequence[dict]) -> dict[str, torch.Tensor]:
    """Stack a list of timeline samples into a batch."""
    out = {}
    for key in ("input_ids", "attention_mask", "domains", "risk_labels",
                "cascade_labels", "event_mask"):
        out[key] = torch.stack([b[key] for b in batch])
    out["citizen_id"] = [b["citizen_id"] for b in batch]
    return out


def build_dataloaders(
    dataset: TimelineDataset,
    batch_size: int = 16,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Split into train/val/test and build dataloaders.

    Deterministic: uses a seeded torch generator so splits are reproducible.
    """
    n = len(dataset)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val, n_test], generator=gen
    )

    common = dict(batch_size=batch_size, collate_fn=collate_fn, num_workers=num_workers)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("TimelineDataset module ready. Run with a timeline JSON to test.")
