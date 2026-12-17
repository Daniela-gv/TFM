import copy
from utils import load_embeddings, create_optuna_loaders, create_loader
import json
import joblib
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_squared_error,
    accuracy_score,
    f1_score
)


class MLP(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden=[256, 128],
        num_classes=3,
        dropout=0.3
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.reg_head = nn.Linear(hidden[1], 1)
        self.cls_head = nn.Linear(hidden[1], num_classes)

    def forward(self, x):

        x = self.encoder(x)

        reg = self.reg_head(x).squeeze(-1)
        cls = self.cls_head(x)

        return reg, cls


def evaluate(model, data_loader, device):

    model.eval()

    all_preds = []
    all_true = []
    all_cls_preds = []
    all_cls_true = []

    with torch.no_grad():

        for X, y_reg, y_cls in data_loader:

            X = X.to(device)

            pred_reg, pred_cls = model(X)

            all_preds.extend(
                pred_reg.cpu().numpy()
            )

            all_true.extend(
                y_reg.cpu().numpy()
            )

            all_cls_preds.extend(
                pred_cls.argmax(dim=1).cpu().numpy()
            )

            all_cls_true.extend(
                y_cls.cpu().numpy()
            )

    all_preds = np.asarray(all_preds)
    all_true = np.asarray(all_true)

    spearman = spearmanr(
        all_true, all_preds
    ).correlation

    if not np.isfinite(spearman):
        spearman = -1.0

    metrics = {
        "mse": mean_squared_error(
            all_true, all_preds
        ),
        "spearman": spearman,
        "accuracy": accuracy_score(
            all_cls_true, all_cls_preds
        ),
        "f1": f1_score(
            all_cls_true,
            all_cls_preds,
            average="macro",
            zero_division=0
        )
    }

    return metrics

def save_predictions(model, test_loader, test_metadata, device, output_path):

    model.eval()

    predicted_classes = []
    true_classes = []

    with torch.no_grad():

        for X, y_reg, y_cls in test_loader:

            X = X.to(device)

            _, logits = model(X)

            predicted_classes.extend(
                logits.argmax(dim=1).cpu().numpy()
            )

            true_classes.extend(
                y_cls.cpu().numpy()
            )

    # Copy metadata to preserve protein and residue information
    predictions_df = test_metadata.copy().reset_index(drop=True)

    predictions_df["predicted_class"] = predicted_classes
    predictions_df["true_class"] = true_classes

    predictions_df.to_csv(output_path, index=False)

    print(f"Predictions saved: {output_path}")

    return predictions_df

def train(
    model,
    train_loader,
    test_loader,
    optimizer,
    cls_weight,
    epochs=50,
    patience=5
):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    loss_reg_fn = nn.MSELoss()
    loss_cls_fn = nn.CrossEntropyLoss()

    best_spearman = -float("inf")
    best_model_state = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "train_loss_reg": [],
        "train_loss_cls": [],
        "val_mse": [],
        "val_spearman": [],
        "val_accuracy": [],
        "val_f1": []
    }

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        total_loss_reg = 0
        total_loss_cls = 0

        for X, y_reg, y_cls in train_loader:

            X = X.to(device)
            y_reg = y_reg.to(device)
            y_cls = y_cls.to(device)

            optimizer.zero_grad()

            pred_reg, pred_cls = model(X)

            loss_reg = loss_reg_fn(
                pred_reg, y_reg
            )

            loss_cls = loss_cls_fn(
                pred_cls, y_cls
            )

            loss = (
                loss_reg
                + cls_weight * loss_cls
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_loss_reg += loss_reg.item()
            total_loss_cls += loss_cls.item()

        avg_loss = total_loss / len(train_loader)
        avg_loss_reg = total_loss_reg / len(train_loader)
        avg_loss_cls = total_loss_cls / len(train_loader)

        # Validation
        metrics = evaluate(
            model,
            test_loader,
            device
        )

        history["train_loss"].append(avg_loss)
        history["train_loss_reg"].append(avg_loss_reg)
        history["train_loss_cls"].append(avg_loss_cls)

        history["val_mse"].append(metrics["mse"])
        history["val_spearman"].append(metrics["spearman"])
        history["val_accuracy"].append(metrics["accuracy"])
        history["val_f1"].append(metrics["f1"])

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Spearman: {metrics['spearman']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )

        # Early stopping
        if metrics["spearman"] > best_spearman:

            best_spearman = metrics["spearman"]

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= patience:
                print("Early stopping triggered")
                break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return history, best_spearman

def run_mlp(
    embedding_type,
    output_dir,
    epochs=50,
    patience=5
):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # File configuration
    config = {
        "seq": {
            "train_npy": "saprot_seq_train.npy",
            "train_csv": "saprot_seq_train.csv",
            "test_npy": "saprot_seq_test.npy",
            "test_csv": "saprot_seq_test.csv",
            "study": "optuna_seq.pkl",
            "model": "final_model_seq.pt"
        },

        "struct": {
            "train_npy": "saprot_struct_train.npy",
            "train_csv": "saprot_struct_train.csv",
            "test_npy": "saprot_struct_test.npy",
            "test_csv": "saprot_struct_test.csv",
            "study": "optuna_struct.pkl",
            "model": "final_model_struct.pt"
        }
    }

    if embedding_type not in config:
        raise ValueError(
            "embedding_type must be 'seq' or 'struct'"
        )

    cfg = config[embedding_type]

    # Load embeddings
    train_embeddings, train_metadata = load_embeddings(
        output_dir / cfg["train_npy"],
        output_dir / cfg["train_csv"]
    )

    test_embeddings, test_metadata = load_embeddings(
        output_dir / cfg["test_npy"],
        output_dir / cfg["test_csv"]
    )

    print(f"Train RMSF class distribution: {train_metadata['rmsf_label'].value_counts(normalize=True)}")
    print(f"Test RMSF class distribution: {test_metadata['rmsf_label'].value_counts(normalize=True)}")

    # Load Optuna parameters
    study = joblib.load(cfg["study"])
    best_params = study.best_params

    print("\nBest parameters:")
    print(best_params)

    # Train/validation split by protein
    train_loader, val_loader = create_optuna_loaders(
        train_embeddings,
        train_metadata,
        group_column="protein_id"
    )

    # Independent test loader
    test_loader = create_loader(
        test_metadata,
        test_embeddings,
        shuffle=False
    )

    X_batch, y_reg_batch, y_cls_batch = next(iter(test_loader))

    np.testing.assert_allclose(
        X_batch.numpy(),
        test_embeddings[:len(X_batch)],
        rtol=1e-5,
        atol=1e-6
    )

    print("Embeddings correctly aligned!")

    # Initialize model
    model = MLP(
        input_dim=train_embeddings.shape[1],
        hidden=[
            best_params["hidden1"],
            best_params["hidden2"]
        ],
        num_classes=3,
        dropout=best_params["dropout"]
    )

    model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"]
    )

    # Training
    history, best_spearman = train(
        model=model,
        train_loader=train_loader,
        test_loader=val_loader,
        optimizer=optimizer,
        cls_weight=best_params["cls_weight"],
        epochs=epochs,
        patience=patience
    )

    print(
        f"\nBest validation Spearman: "
        f"{best_spearman:.4f}"
    )

    # Save best model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "best_params": best_params,
            "history": history,
            "best_val_spearman": best_spearman,
            "input_dim": train_embeddings.shape[1]
        },
        cfg["model"]
    )

    print(f"Model saved: {cfg['model']}")

    # Final independent evaluation
    test_metrics = evaluate(
        model,
        test_loader,
        device
    )

    print("\nFINAL TEST METRICS")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save residue-level predictions
    predictions_df = save_predictions(
        model=model,
        test_loader=test_loader,
        test_metadata=test_metadata,
        device=device,
        output_path=output_dir / f"predictions_{embedding_type}.csv"
    )

    return model, history, test_metrics