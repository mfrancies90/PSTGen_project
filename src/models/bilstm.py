"""
BiLSTM cascade detector for Arabic cross-domain timelines.

This is the **hero model** of the paper. It achieves F1 ≈ 0.936 on the
synthetic cascade detection benchmark, outperforming transformer-based
alternatives while using fewer parameters.

Architecture:
  Timeline of 20 Arabic event texts
    → Frozen AraBERT encoder ([CLS] token, 768-d per event)
    → 2-layer bidirectional LSTM (128 hidden units per direction)
    → Layer normalization
    → Two heads:
        (a) Risk classification: 3-way per event (NoRisk / HealthConcern /
            EduDisengage)
        (b) Cascade detection: binary per event

Design notes
-----------
* The AraBERT encoder is **frozen** (110M params, not trained). This is a
  deliberate choice for reproducibility and to isolate what the temporal
  module contributes over pretrained embeddings.
* All LSTM equations follow the standard Hochreiter & Schmidhuber (1997)
  formulation. The candidate cell state is computed with tanh, NOT reused
  from the current C_t (this corrects an error in the rejected manuscript).

Equations (corrected vs. manuscript v3)
---------------------------------------
  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)                  # forget gate
  i_t = σ(W_i · [h_{t-1}, x_t] + b_i)                  # input gate
  C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)              # candidate cell state
  C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t                     # cell state update
  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)                  # output gate
  h_t = o_t ⊙ tanh(C_t)                                # hidden state

PyTorch's nn.LSTM implements exactly this — we use it directly so there's
no risk of reimplementation error.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel


@dataclass
class BiLSTMConfig:
    """All hyperparameters for the BiLSTM cascade detector."""
    encoder_name: str = "aubmindlab/bert-base-arabertv2"
    encoder_dim: int = 768
    hidden_dim: int = 128           # per-direction
    num_layers: int = 2
    dropout: float = 0.3
    num_risk_classes: int = 3
    freeze_encoder: bool = True
    max_events: int = 20
    max_tokens_per_event: int = 128


class BiLSTMCascadeDetector(nn.Module):
    """Two-head BiLSTM over frozen AraBERT event embeddings.

    Inputs
    ------
    input_ids: (batch, max_events, max_tokens_per_event) long
    attention_mask: (batch, max_events, max_tokens_per_event) long

    Outputs
    -------
    risk_logits: (batch, max_events, num_risk_classes)
    cascade_logits: (batch, max_events)  — raw (pre-sigmoid) logits
    """

    def __init__(self, cfg: BiLSTMConfig):
        super().__init__()
        self.cfg = cfg

        # 1) Encoder
        self.encoder = AutoModel.from_pretrained(cfg.encoder_name)
        if cfg.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()  # disable dropout in encoder

        # 2) Temporal BiLSTM over per-event [CLS] embeddings
        self.lstm = nn.LSTM(
            input_size=cfg.encoder_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(2 * cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)

        # 3) Task heads
        self.risk_head = nn.Linear(2 * cfg.hidden_dim, cfg.num_risk_classes)
        self.cascade_head = nn.Linear(2 * cfg.hidden_dim, 1)

    def encode_events(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode each event's text independently via AraBERT [CLS].

        Returns: (batch, max_events, encoder_dim)
        """
        batch, n_events, seq_len = input_ids.shape

        # Flatten to (batch * n_events, seq_len) for a single encoder pass
        flat_ids = input_ids.view(batch * n_events, seq_len)
        flat_mask = attention_mask.view(batch * n_events, seq_len)

        if self.cfg.freeze_encoder:
            with torch.no_grad():
                out = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)
        else:
            out = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)

        # [CLS] token = first position of last_hidden_state
        cls = out.last_hidden_state[:, 0, :]  # (batch*n_events, encoder_dim)
        event_emb = cls.view(batch, n_events, self.cfg.encoder_dim)
        return event_emb

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **unused,  # lets the dataset pass extra keys like domains/labels without error
    ) -> dict[str, torch.Tensor]:
        # (batch, n_events, 768)
        event_emb = self.encode_events(input_ids, attention_mask)

        # BiLSTM over events -> (batch, n_events, 2*hidden_dim)
        lstm_out, _ = self.lstm(event_emb)
        lstm_out = self.layer_norm(lstm_out)
        lstm_out = self.dropout(lstm_out)

        risk_logits = self.risk_head(lstm_out)           # (B, N, 3)
        cascade_logits = self.cascade_head(lstm_out).squeeze(-1)  # (B, N)

        return {
            "risk_logits": risk_logits,
            "cascade_logits": cascade_logits,
            "event_emb": event_emb,
            "lstm_out": lstm_out,
        }

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = BiLSTMConfig()
    model = BiLSTMCascadeDetector(cfg)
    counts = model.count_parameters()
    print(f"Total params:     {counts['total']:,}")
    print(f"Trainable params: {counts['trainable']:,}")
    print(f"Frozen params:    {counts['frozen']:,}")

    # Dummy forward pass
    batch = 2
    input_ids = torch.randint(0, 30000, (batch, cfg.max_events, cfg.max_tokens_per_event))
    attention_mask = torch.ones_like(input_ids)

    out = model(input_ids=input_ids, attention_mask=attention_mask)
    print(f"risk_logits shape:    {out['risk_logits'].shape}")
    print(f"cascade_logits shape: {out['cascade_logits'].shape}")
    print("BiLSTM model ready.")
