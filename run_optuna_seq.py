import optuna
from optuna_MLP import objective
from utils import create_optuna_loaders, load_embeddings
import json
from pathlib import Path
import time
import joblib


data_dir = Path.cwd()

train_embeddings, train_metadata = load_embeddings(
    data_dir / "saprot_seq_train.npy",
    data_dir / "saprot_seq_train.csv"
)

# Create loaders for OPTUNA
train_loader_opt, val_loader = create_optuna_loaders(
    train_embeddings,
    train_metadata,
    group_column="protein_id"
)

print(train_metadata["rmsf_label"].value_counts(normalize=True))


start = time.time()

# RUN OPTUNA
study_seq = optuna.create_study(
    direction="maximize"
)

study_seq.optimize(
    lambda trial: objective(
        trial,
        train_loader_opt,
        val_loader,
        input_dim = train_embeddings.shape[1]
    ),
    show_progress_bar=True,
    n_trials=100
)


#elapsed = time.time() - start

# print(
#     f"Trial {trial.number} finished "
#     f"in {elapsed:.1f}s "
#     f"score={val_score:.4f}")

# Save study
joblib.dump(study_seq,
            "optuna_seq.pkl"
            )

# Save best parameters
with open("best_params_seq.json", "w") as f:
    json.dump(
        study_seq.best_params,
        f,
        indent=4
    )