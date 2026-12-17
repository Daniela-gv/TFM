from utils import create_transformer_loaders, plot_history
from Transformer_model import *
import torch
from pathlib import Path
import joblib
import pandas as pd

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load Optuna study
study_transformer_seq = joblib.load(
    "study_transformer_seq.pkl"
)

best_params = study_transformer_seq.best_params

# Directories
metadata_dir = Path.cwd().parent / "new_database"
embeddings_dir = Path.cwd() / "t_seq_embeddings"

# Create loaders
train_loader, val_loader, test_loader, test_protein_ids = create_transformer_loaders(
    model_options="saprot_seq",
    metadata_dir=metadata_dir,
    embeddings_dir=embeddings_dir,
    batch=best_params["batch_size"]
)

# Initialise optimised Transformer
input_dim = train_loader.dataset.X[0].shape[1]

model_cnn = RMSFTransformer(
    input_dim=input_dim,
    d_model=best_params["d_model"],
    nhead=best_params["nhead"],
    num_layers=best_params["num_layers"],
    dim_feedforward=best_params["dim_feedforward"],
    dropout=best_params["dropout"],
    num_classes=3
)

model_cnn, history_cnn, best_epoch_cnn, best_spearman_cnn = train_transformer(
    model=model_cnn,
    train_loader=train_loader,
    val_loader=val_loader,
    device=device,
    epochs=100,
    lr=best_params["lr"],
    weight_decay=best_params["weight_decay"],
    cls_weight=best_params["cls_weight"],
    patience=20,
    verbose=True
)


# Save best model
torch.save(
    model_cnn.state_dict(),
    "final_transformer_seq.pt"
)

# Independent test evaluation
test_metrics_cnn = evaluate_transformer(
    model_cnn,
    test_loader,
    device
)

print("\nCNN + TRANSFORMER TEST METRICS")

for metric, value in test_metrics_cnn.items():
    print(f"{metric}: {value:.4f}")


# Save residue-level predictions
df_predictions = save_transformer_predictions(
    model=model_cnn,
    loader=test_loader,
    protein_ids=test_protein_ids,
    output_path="transformer_seq_predictions.csv",
    device=device
)

plot_history(
    history=history_cnn,
    model_name="Transformer Sequence",
    output_dir="results",
    best_epoch=best_epoch_cnn,
    cls_weight=1.0
)