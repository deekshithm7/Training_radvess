# models/classifier.py
# ============================================================
#  Audio-only Emotion Classifier for RAVDESS
#
#  Architecture:
#    1. Project audio [B, T, audio_input_dim] → [B, T, d_model]
#    2. Positional encoding
#    3. Transformer encoder (num_heads, dropout)
#    4. Mean-pool over time → [B, d_model]
#    5. MLP head → [B, num_classes]
#
#  Designed for RAVDESS 8-class emotion recognition.
# ============================================================

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)   # [L, 1]
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # [1, L, d_model]

    def forward(self, x):
        # x: [B, T, d_model]
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultimodalEmotionModel(nn.Module):
    """
    Audio-only Transformer-based classifier compatible with RAVDESS pipeline.

    cfg fields used:
        model.audio_input_dim  : WavLM hidden size (768)
        model.d_model          : internal width (256)
        model.num_heads        : attention heads (8)
        model.dropout          : dropout rate (0.1)
        model.num_classes      : 8 for RAVDESS
    """

    def __init__(self, cfg: dict):
        super().__init__()
        m   = cfg["model"]
        self.d_model     = m["d_model"]
        self.num_classes = m["num_classes"]
        dropout          = m["dropout"]
        audio_dim        = m["audio_input_dim"]
        n_heads          = m["num_heads"]

        # ── Input projection ─────────────────────────────────
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )

        # ── Positional encoding ───────────────────────────────
        self.pos_enc = PositionalEncoding(self.d_model, dropout=dropout)

        # ── Transformer encoder ───────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,          # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # ── Classification head ───────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model // 2, self.num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        audio: torch.Tensor,            # [B, T_a, audio_input_dim]
        audio_mask: torch.Tensor = None, # [B, T_a]  True = padding
        **kwargs,                        # absorbs unused text/visual args
    ):
        # 1. Project + positional encoding
        x = self.audio_proj(audio)          # [B, T, d_model]
        x = self.pos_enc(x)

        # 2. Transformer (src_key_padding_mask: True = ignore position)
        x = self.transformer(x, src_key_padding_mask=audio_mask)  # [B, T, d_model]

        # 3. Mean-pool over non-padding positions
        if audio_mask is not None:
            # Invert mask: 1 for real tokens, 0 for padding
            valid = (~audio_mask).float().unsqueeze(-1)  # [B, T, 1]
            num_valid = valid.sum(dim=1).clamp(min=1)    # [B, 1]
            pooled = (x * valid).sum(dim=1) / num_valid  # [B, d_model]
        else:
            pooled = x.mean(dim=1)                       # [B, d_model]

        # 4. Classify
        logits = self.classifier(pooled)   # [B, num_classes]

        # Return (logits, info_dict) to stay compatible with evaluate.py
        return logits, {}
