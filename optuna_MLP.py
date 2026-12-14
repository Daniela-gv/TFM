from MLP_model import MLP
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, mean_squared_error
from scipy.stats import spearmanr

# OPTUNA OBJECTIVE

# Hyperparameter search objective.
# The model is trained on a protein-level train split
# and evaluated on a protein-level validation split.
# Optuna maximizes validation Spearman correlation.

def objective(
    trial,
    train_loader_opt,
    val_loader,
    input_dim
):
    # Architecture hyperparameters
    hidden1 = trial.suggest_categorical(
        "hidden1",
        [128, 256, 512]
    )

    hidden2 = trial.suggest_categorical(
        "hidden2",
        [64, 128, 256]
    )

    dropout = trial.suggest_float(
        "dropout",
        0.1,
        0.6
    )

    # Optimizer hyperparameters
    lr = trial.suggest_float(
        "lr",
        1e-5,
        1e-2,
        log=True
    )
    # Multi-task loss weighting
    weight_decay = trial.suggest_float(
        "weight_decay",
        1e-8,
        1e-2,
        log=True
    )

    # Relative contribution of the classification task
    # to the total training loss.
    cls_weight = trial.suggest_float(
        "cls_weight",
        0.01,
        10,
        log=True
    )

    model = MLP(
        input_dim=input_dim,
        hidden=[hidden1, hidden2],
        num_classes=3,
        dropout=dropout
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    epochs = 50
    patience = 5
    history, best_spearman = train(
        model=model,
        train_loader=train_loader_opt,
        test_loader=val_loader,
        optimizer=optimizer,
        cls_weight=cls_weight,
        epochs=epochs,
        patience=patience
    )

    trial.set_user_attr(
        "history",
        history
    )

    return best_spearman


# MLP train
def train(
        model,
        train_loader,
        test_loader,
        optimizer,
        cls_weight,
        epochs,
        patience
):
    device =torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion_reg = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()

    best_spearmanr = -np.inf
    patience_counter = 0

    history = {

        "train_loss": [],
        "train_loss_reg": [],
        "train_loss_cls": [],

        "val_mse": [],
        "val_spearmanr": [],
        "val_accuracy": [],
        "val_f1": []
    }

    for epoch in range(epochs):

        # Train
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

            loss_reg = criterion_reg(pred_reg, y_reg)
            loss_cls = criterion_cls(pred_cls, y_cls)

            loss = loss_reg + cls_weight * loss_cls

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_loss_reg += loss_reg.item()
            total_loss_cls += loss_cls.item()

        avg_loss = total_loss / len(train_loader)
        avg_loss_reg = total_loss_reg / len(train_loader)
        avg_loss_cls = total_loss_cls / len(train_loader)

        # Validation
        model.eval()

        all_preds = []
        all_true = []

        all_cls_preds = []
        all_cls_true = []

        with torch.no_grad():

            for X, y_reg, y_cls in test_loader:

                X = X.to(device)

                pred_reg, pred_cls = model(X)

                all_preds.extend(pred_reg.cpu().numpy())
                all_true.extend(y_reg.numpy())

                cls_pred = pred_cls.argmax(dim=1).cpu().numpy()

                all_cls_preds.extend(cls_pred)
                all_cls_true.extend(y_cls.numpy())

        mse = mean_squared_error(all_true, all_preds)

        spearman = spearmanr(
            all_true,
            all_preds
        ).correlation

        accuracy = accuracy_score(
            all_cls_true,
            all_cls_preds
        )

        f1 = f1_score(
            all_cls_true,
            all_cls_preds,
            average="macro"
        )

        history["train_loss"].append(avg_loss)
        history["train_loss_reg"].append(avg_loss_reg)
        history["train_loss_cls"].append(avg_loss_cls)

        history["val_mse"].append(mse)
        history["val_spearmanr"].append(spearman)
        history["val_accuracy"].append(accuracy)
        history["val_f1"].append(f1)

        # Early stopping
        if spearman > best_spearmanr:

            best_spearmanr = spearman
            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= patience:
                break

    return history, best_spearmanr