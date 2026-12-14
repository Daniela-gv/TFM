import optuna
from optuna_MLP import objective
from utils import create_optuna_loaders, load_embeddings
import json
from pathlib import Path
import time
import joblib


data_dir = Path.cwd()

train_embeddings, train_metadata = load_embeddings(
    data_dir / "saprot_struct_train.npy",
    data_dir / "saprot_struct_train.csv"
)

# Create loaders for OPTUNA
train_loader_opt, val_loader = create_optuna_loaders(
    train_embeddings,
    train_metadata,
    group_column="protein_id"
)

print(train_metadata["rmsf_label"].value_counts(normalize=True))


# RUN OPTUNA
study_struct = optuna.create_study(
    direction="maximize"
)

study_struct.optimize(
    lambda trial: objective(
        trial,
        train_loader_opt,
        val_loader,
        input_dim = train_embeddings.shape[1]
    ),
    show_progress_bar=True,
    n_trials=100
)


# Save study
joblib.dump(study_struct,
            "optuna_struct.pkl"
            )

# Save best parameters
with open("best_params_struct.json", "w") as f:
    json.dump(
        study_struct.best_params,
        f,
        indent=4
    )