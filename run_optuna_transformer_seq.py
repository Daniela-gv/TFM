import optuna
from optuna_transformer_seq import objective_transformer
from utils import (create_transformer_loaders,collate_fn)
import json
from pathlib import Path
import time
import joblib
import torch

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

sampler = optuna.samplers.TPESampler(
    seed=42
)

pruner = optuna.pruners.MedianPruner(
    n_startup_trials=5,
    n_warmup_steps=15
)

study_transformer_seq = optuna.create_study(
    direction="maximize",
    sampler=sampler,
    pruner=pruner,
    study_name="study_transformer_seq"
)

study_transformer_seq.optimize(
    objective_transformer,
    n_trials=25
)

print("\nBEST TRIAL")
print("Best validation Spearman:", study_transformer_seq.best_value)

print("\nBEST PARAMETERS")
for key, value in study_transformer_seq.best_params.items():
    print(f"{key}: {value}")

joblib.dump(
    study_transformer_seq,
    "study_transformer_seq.pkl"
)

# Save best parameters
with open("best_params_transf_seq.json", "w") as f:
    json.dump(
        study_transformer_seq.best_params,
        f,
        indent=4
    )