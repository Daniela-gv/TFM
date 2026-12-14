import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=10000):
        super().__init__()

        position = torch.arange(
            max_len, dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)].to(dtype=x.dtype)


class RMSFTransformer(nn.Module):

    def __init__(
        self,
        input_dim,
        d_model=256,
        nhead=8,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.2,
        num_classes=3
    ):
        super().__init__()

        # Project SaProt embeddings to Transformer dimension
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model)
        )

        # Add positional information
        self.positional_encoding = PositionalEncoding(d_model)

        self.input_dropout = nn.Dropout(dropout)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_norm = nn.LayerNorm(d_model)

        # Regression head
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

        # Classification head
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, mask):

        # Input projection
        x = self.input_projection(x)

        # Positional encoding
        x = self.positional_encoding(x)
        x = self.input_dropout(x)

        # Self-attention within each protein
        x = self.transformer(
            x,
            src_key_padding_mask=~mask.bool()
        )

        x = self.output_norm(x)

        # Residue-level predictions
        reg = self.reg_head(x).squeeze(-1)
        cls = self.cls_head(x)

        return reg, cls