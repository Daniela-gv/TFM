from MLP_model import   run_mlp
from pathlib import Path
from utils import plot_history
import numpy as np
import torch

output_dir = Path.cwd()

# Sequence-only model
model_seq, history_seq, metrics_seq = run_mlp(
    embedding_type="seq",
    output_dir=output_dir,
    epochs=500,
    patience=50
)
# Results plots

best_epoch = np.argmax(history_seq["val_spearman"]) + 1

checkpoint = torch.load(
    "final_model_seq.pt",
    map_location="cpu",
    weights_only=False
)

cls_weight = checkpoint["best_params"]["cls_weight"]

plot_history(
    history=history_seq,
    model_name="MLP Seq-only",
    output_dir=output_dir,
    best_epoch=best_epoch,
    cls_weight=cls_weight,
)