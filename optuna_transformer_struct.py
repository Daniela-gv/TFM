from Transformer_model import *
from utils import create_transformer_loaders, collate_fn
import numpy as np
import torch
import gc
from pathlib import Path
from torch.utils.data import DataLoader

# OPTUNA OBJECTIVE

# Hyperparameter search objective.
# The model is trained on a protein-level train split
# and evaluated on a protein-level validation split.
# Optuna maximizes validation Spearman correlation.

metadata_dir = Path.cwd().parent / "new_database"
embeddings_dir =  Path.cwd() / "t_struct_embeddings"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, _ = create_transformer_loaders(
    model_options="saprot_struct",
    metadata_dir=metadata_dir,
    embeddings_dir=embeddings_dir,
    batch=4
)

train_dataset = train_loader.dataset
val_dataset = val_loader.dataset

input_dim = train_dataset.X[0].shape[-1]

def create_optuna_loaders(batch_size):

    train_loader_trial = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader_trial = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_loader_trial, val_loader_trial


def objective_transformer(trial):

    # Architecture hyperparameters
    d_model = trial.suggest_categorical(
        "d_model", [128, 256, 384]
    )

    nhead = trial.suggest_categorical(
        "nhead", [4, 8]
    )

    num_layers = trial.suggest_int(
        "num_layers", 1, 3
    )

    dim_feedforward = trial.suggest_categorical(
        "dim_feedforward", [256, 512, 1024]
    )

    dropout = trial.suggest_float(
        "dropout", 0.1, 0.4
    )

    # Training hyperparameters
    lr = trial.suggest_float(
        "lr", 1e-5, 5e-4, log=True
    )

    weight_decay = trial.suggest_float(
        "weight_decay", 1e-6, 1e-2, log=True
    )

    cls_weight = trial.suggest_float(
        "cls_weight", 0.3, 2.0
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [4, 8, 16]
    )

    # Create loaders
    train_loader_trial, val_loader_trial = create_optuna_loaders(
        batch_size
    )

    # Initialise Transformer
    model = RMSFTransformer(
        input_dim=input_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        num_classes=3
    )

    try:
        # Train model
        model, history, best_epoch, best_spearman = train_transformer(
            model=model,
            train_loader=train_loader_trial,
            val_loader=val_loader_trial,
            epochs=80,
            lr=lr,
            device=device,
            weight_decay=weight_decay,
            cls_weight=cls_weight,
            patience=15,
            trial=trial,
            verbose=False
        )

        trial.set_user_attr("best_epoch", best_epoch)

        return best_spearman

    finally:
        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

