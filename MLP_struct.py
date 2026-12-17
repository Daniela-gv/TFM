from MLP_model import run_mlp
from pathlib import Path
from utils import plot_history
import numpy as np
import torch

output_dir = Path.cwd()

# Sequence + structure model
model_struct, history_struct, metrics_struct = run_mlp(
    embedding_type="struct",
    output_dir=output_dir,
    epochs=5000,
    patience=100
)

# Results plots

best_epoch = np.argmax(history_struct["val_spearman"]) + 1

checkpoint = torch.load(
    "final_model_struct.pt",
    map_location="cpu",
    weights_only=False
)

cls_weight = checkpoint["best_params"]["cls_weight"]


plot_history(
    history=history_struct,
    model_name="MLP Struct",
    output_dir=output_dir,
    best_epoch=best_epoch,
    cls_weight=cls_weight)
