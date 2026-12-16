import copy
import numpy as np
import torch
import torch.nn.functional as F

from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_squared_error,
    accuracy_score,
    f1_score
)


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


def evaluate_transformer(model, loader, device):

    model.eval()

    all_reg_true = []
    all_reg_pred = []

    all_cls_true = []
    all_cls_pred = []

    with torch.no_grad():

        for X, mask, y_reg, y_cls in loader:

            X = X.to(device)
            mask = mask.to(device)
            y_reg = y_reg.to(device)
            y_cls = y_cls.to(device)

            # Forward pass
            pred_reg, pred_cls = model(X, mask)

            # Remove padding positions
            pred_reg = pred_reg[mask]
            true_reg = y_reg[mask]

            pred_cls = pred_cls[mask]
            true_cls = y_cls[mask]

            # Classification predictions
            pred_labels = torch.argmax(pred_cls, dim=-1)

            # Store regression results
            all_reg_true.append(true_reg.cpu().numpy())
            all_reg_pred.append(pred_reg.cpu().numpy())

            # Store classification results
            all_cls_true.append(true_cls.cpu().numpy())
            all_cls_pred.append(pred_labels.cpu().numpy())

    # Concatenate all residues
    all_reg_true = np.concatenate(all_reg_true)
    all_reg_pred = np.concatenate(all_reg_pred)

    all_cls_true = np.concatenate(all_cls_true)
    all_cls_pred = np.concatenate(all_cls_pred)

    # Regression metrics
    mse = mean_squared_error(
        all_reg_true,
        all_reg_pred
    )

    spearman = spearmanr(
        all_reg_true,
        all_reg_pred
    ).statistic

    # Classification metrics
    accuracy = accuracy_score(
        all_cls_true,
        all_cls_pred
    )

    f1 = f1_score(
        all_cls_true,
        all_cls_pred,
        average="macro",
        zero_division=0
    )

    return {
        "mse": mse,
        "spearman": spearman,
        "accuracy": accuracy,
        "f1": f1
    }


def train_transformer(
    model,
    train_loader,
    val_loader,
    device,
    epochs=100,
    lr=1e-4,
    weight_decay=1e-4,
    cls_weight=1.0,
    patience=15
):

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    history = {
        "train_loss": [],
        "train_loss_reg": [],
        "train_loss_cls": [],
        "val_mse": [],
        "val_spearman": [],
        "val_accuracy": [],
        "val_f1": []
    }

    best_spearman = -np.inf
    best_epoch = 0
    best_state = None

    patience_counter = 0

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
        total_loss_reg = 0.0
        total_loss_cls = 0.0

        total_residues = 0

        for X, mask, y_reg, y_cls in train_loader:

            X = X.to(device)
            mask = mask.to(device)
            y_reg = y_reg.to(device)
            y_cls = y_cls.to(device)

            optimizer.zero_grad()

            # Forward pass
            pred_reg, pred_cls = model(X, mask)

            # Remove padding positions
            pred_reg_valid = pred_reg[mask]
            y_reg_valid = y_reg[mask]

            pred_cls_valid = pred_cls[mask]
            y_cls_valid = y_cls[mask]

            # Multitask losses
            loss_reg = F.mse_loss(
                pred_reg_valid,
                y_reg_valid
            )

            loss_cls = F.cross_entropy(
                pred_cls_valid,
                y_cls_valid
            )

            loss = loss_reg + cls_weight * loss_cls

            # Backpropagation
            loss.backward()

            optimizer.step()

            # Accumulate losses weighted by valid residues
            n_residues = mask.sum().item()

            total_loss += loss.item() * n_residues
            total_loss_reg += loss_reg.item() * n_residues
            total_loss_cls += loss_cls.item() * n_residues

            total_residues += n_residues

        # Mean training losses
        train_loss = total_loss / total_residues
        train_loss_reg = total_loss_reg / total_residues
        train_loss_cls = total_loss_cls / total_residues

        # Validation
        val_metrics = evaluate_transformer(
            model,
            val_loader,
            device
        )

        # Store history
        history["train_loss"].append(train_loss)
        history["train_loss_reg"].append(train_loss_reg)
        history["train_loss_cls"].append(train_loss_cls)

        history["val_mse"].append(val_metrics["mse"])
        history["val_spearman"].append(val_metrics["spearman"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1"])

        # Early stopping based on validation Spearman
        current_spearman = val_metrics["spearman"]

        if np.isfinite(current_spearman) and current_spearman > best_spearman:

            best_spearman = current_spearman
            best_epoch = epoch + 1

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:
            patience_counter += 1

        # Print epoch results
        print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val MSE: {val_metrics['mse']:.4f} | "
            f"Val Spearman: {current_spearman:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f}"
        )

        # Stop if validation performance does not improve
        if patience_counter >= patience:

            print(
                f"\nEarly stopping at epoch {epoch + 1}"
            )

            break

    # Restore best model
    if best_state is None:
        raise RuntimeError(
            "No valid validation Spearman was obtained."
        )

    model.load_state_dict(best_state)

    print(
        f"\nBest epoch: {best_epoch} | "
        f"Best validation Spearman: {best_spearman:.4f}"
    )

    return model, history, best_epoch, best_spearman
