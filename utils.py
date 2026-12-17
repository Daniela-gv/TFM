import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import train_test_split
import json


def get_folders(root):
    """
    Retrieve all MDRepo protein folders found in the root directory.

    Parameters
    root : str or pathlib.Path
        Root directory containing protein subfolders.

    Returns
    list[pathlib.Path]
        Sorted list of protein folders.
    """

    # Select MDRepo protein directories
    folders = sorted([
        folder for folder in Path(root).iterdir()
        if folder.is_dir() and folder.name.startswith("MDR0")
    ])

    return folders


def load_all_data(folders):
    """
    Load and combine protein-level CSV files into a single DataFrame.

    Parameters
    folders : list[pathlib.Path]
        Protein directories containing annotation CSV files.

    Returns
    tuple
        full_df : pandas.DataFrame
            Combined dataset.
        folder_map : dict
            Mapping between protein identifiers and folders.
    """

    dfs = []
    folder_map = {}

    for folder in folders:

        # Load the protein annotation table
        csv_file = next(Path(folder).glob("*.csv"))
        df = pd.read_csv(csv_file)

        dfs.append(df)
        folder_map[folder.name] = folder

    # Merge all protein datasets into a single table
    full_df = pd.concat(dfs, ignore_index=True)

    return full_df, folder_map


def split_groups(df, folder_map, test_size=0.2, random_state=42):
    """
    Split the dataset into training and test sets at the protein level.

    Residues belonging to the same protein are kept together to
    prevent information leakage between training and test sets.

    Parameters
    df : pandas.DataFrame
        Complete dataset.
    folder_map : dict
        Mapping between protein identifiers and folders.
    test_size : float, default=0.2
        Fraction of proteins assigned to the test set.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    tuple
        train_df, test_df, train_proteins, test_proteins, split_info
    """

    # Keep all residues from the same protein in the same dataset
    gss = GroupShuffleSplit(
        test_size=test_size,
        random_state=random_state
    )

    groups = df["protein_id"]

    train_idx, test_idx = next(
        gss.split(df, groups=groups)
    )

    train_df = df.loc[train_idx]
    test_df = df.loc[test_idx]

    # Get protein identifiers for each split
    train_proteins = sorted(train_df["protein_id"].unique())
    test_proteins = sorted(test_df["protein_id"].unique())

    # Recover the corresponding folder paths
    train_folders = [folder_map[p] for p in train_proteins]
    test_folders = [folder_map[p] for p in test_proteins]

    # Store split metadata for reproducibility
    split_info = {
        "n_train_proteins": len(train_proteins),
        "n_test_proteins": len(test_proteins),
        "test_size": test_size,
        "random_state": random_state,
        "train": train_proteins,
        "test": test_proteins
    }

    return (
        train_df,
        test_df,
        train_folders,
        test_folders,
        split_info
    )


def prepare_data(root):
    """
    Execute the complete data loading and train/test split workflow.

    Parameters
    root : str or pathlib.Path
        Root directory containing protein folders.

    Returns
    dict
        Dictionary containing datasets, protein splits and
        split metadata.
    """

    # Discover available protein folders
    folders = get_folders(root)

    # Load all protein annotation tables
    full_df, folder_map = load_all_data(folders)

    # Create protein-level train/test split
    train_df, test_df, train_folders, test_folders, split_info = (
        split_groups(full_df, folder_map)
    )

    return {
        "train_df": train_df,
        "test_df": test_df,
        "train_folders": train_folders,
        "test_folders": test_folders,
        "split_info": split_info
    }


def save_embeddings(
        embeddings: np.ndarray,
        df: pd.DataFrame,
        embedding_file: Path,
        metadata_file: Path
) -> None:

    np.save(
        embedding_file,
        embeddings
    )

    df.to_csv(
        metadata_file,
        index=False
    )

    print(
        f"Saved embeddings to {embedding_file}"
    )

    print(
        f"Saved metadata to {metadata_file}"
    )


def generate_embeddings(
    df: pd.DataFrame,
    model_config: dict,
    tokenizer,
    model,
    output_dir: Path,
    force_recompute: bool = True,
) -> np.ndarray:
    """
    Generate residue-level embeddings using a pretrained protein language model.

    Parameters
    df : pd.DataFrame
        DataFrame containing one row per residue.

    model_config : dict
        Model configuration dictionary containing:

        - embedding_name : name used to save embeddings.
        - sequence_column : dataframe column containing model input tokens.

        Example:
        {
            "embedding_name": "saprot_seq_embeddings",
            "sequence_column": "AA_seq_only"
        }

    tokenizer : transformers.PreTrainedTokenizer
        Tokenizer associated with the pretrained model.

    model : transformers.PreTrainedModel
        Pretrained protein language model used to generate
        contextual residue embeddings.

    output_dir : pathlib.Path
        Directory where embeddings will be stored.

    force_recompute : bool, default=False
        If True, regenerate embeddings even when a saved file
        already exists.

    Returns
    np.ndarray
        Embedding matrix of shape
        (n_residues, embedding_dim).

    Notes
    -----
    The input sequence is reconstructed by concatenating the
    residue-level tokens stored in the specified sequence column.

    Embeddings are extracted from the final hidden layer of the
    pretrained model in inference mode.
    """

    # Validate inputs

    sequence_column = model_config["sequence_column"]
    embedding_name = model_config["embedding_name"]

    if sequence_column not in df.columns:
        raise ValueError(
            f"Column '{sequence_column}' not found in dataframe."
        )

    # Prepare output path

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    embedding_file = (
            output_dir /
            f"{embedding_name}.npy"
    )

    metadata_file = (
            output_dir /
            f"{embedding_name}.csv"
    )

    # Load cached embeddings if available

    if (embedding_file.exists()
            and metadata_file.exists()
            and not force_recompute
    ):
        print(
            f"Loading existing embeddings from "
            f"{embedding_file}"
        )

        return np.load(embedding_file)

    # Configure device

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.eval()
    model.to(device)

    # Process each protein separately to preserve biological context
    all_embeddings = []
    embeddings_path = Path(output_dir) / f"{model_config['embedding_name']}"
    embeddings_path.mkdir(
        parents=True,
        exist_ok=True
    )
    for protein_id, protein_df in df.groupby("protein_id", sort=False):
        sequence = "".join(
            protein_df[sequence_column]
            .astype(str)
        )

        # Tokenize sequence
        inputs = tokenizer(
            sequence,
            return_tensors="pt",
            add_special_tokens=False
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # Generate embeddings

        with torch.no_grad():

            outputs = model(
                **inputs,
                output_hidden_states=True
            )

        protein_embeddings = (
            outputs.hidden_states[-1][0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        assert len(protein_embeddings) == len(protein_df), (
            f"{protein_id}: "
            f"{len(protein_embeddings)} embeddings != "
            f"{len(protein_df)} residues"
        )

        np.save(embeddings_path / f"{protein_id}_{model_config['embedding_name']}.npy",
                protein_embeddings)

        all_embeddings.append(protein_embeddings)

    embeddings = np.vstack(all_embeddings)

    print(
        f"Processed "
        f"{df['protein_id'].nunique()} proteins"
    )

    # Validation

    assert len(df) == len(embeddings), (
        f"Mismatch between dataframe rows ({len(df)}) "
        f"and embeddings ({len(embeddings)})"
    )

    assert embeddings.ndim == 2

    assert not np.isnan(embeddings).any(), (
        "Embeddings contain NaN values"
    )

    # Save data
    save_embeddings(
        embeddings,
        df,
        embedding_file,
        metadata_file
    )

    return embeddings

def load_embeddings(
    embedding_file: Path,
    metadata_file: Path,
):
    """
    Load embeddings and associated metadata.
    """

    embeddings = np.load(
        embedding_file
    )

    metadata = pd.read_csv(
        metadata_file
    )

    assert len(embeddings) == len(metadata), (
        f"Mismatch between embeddings "
        f"({len(embeddings)}) and metadata "
        f"({len(metadata)})"
    )

    return embeddings, metadata


class ResidueDataset(Dataset):
    def __init__(self, X, y_reg, y_cls):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_reg = torch.tensor(y_reg, dtype=torch.float32)
        self.y_cls = torch.tensor(y_cls, dtype=torch.long)

        print("X:", len(self.X))
        print("y_reg:", len(self.y_reg))
        print("y_cls:", len(self.y_cls))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_reg[idx], self.y_cls[idx]

def create_loader(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = False,
):
    """
    Create a PyTorch DataLoader from residue embeddings and
    RMSF target variables.

    Parameters
    df : pd.DataFrame
        Metadata associated with the embeddings. Must contain
        'rmsf_z_value' and 'rmsf_label' columns.

    embeddings : np.ndarray
        Residue-level embedding matrix of shape
        (n_residues, embedding_dim).

    batch_size : int, default=32
        Number of samples per batch.

    shuffle : bool, default=False
        Whether to shuffle the dataset.

    Returns
    torch.utils.data.DataLoader
        DataLoader ready for model training or evaluation.
    """

    # Ensure metadata and embeddings remain aligned
    assert len(df) == len(embeddings), (
        f"Metadata rows ({len(df)}) do not match "
        f"embedding count ({len(embeddings)})"
    )

    dataset = ResidueDataset(
        embeddings,
        df["rmsf_z_value"].to_numpy(np.float32),
        df["rmsf_label"].to_numpy(np.int32),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )


def create_optuna_loaders(
    train_embeddings,
    train_metadata,
    group_column="protein_id",
    batch_size=64
):

    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, val_idx = next(
        gss.split(
            train_metadata,
            groups=train_metadata[group_column]
        )
    )

    train_embeddings_opt = train_embeddings[train_idx]
    val_embeddings = train_embeddings[val_idx]

    train_metadata_opt = (
        train_metadata
        .iloc[train_idx]
        .reset_index(drop=True)
    )

    val_metadata = (
        train_metadata
        .iloc[val_idx]
        .reset_index(drop=True)
    )

    train_loader_opt = create_loader(
        train_metadata_opt,
        train_embeddings_opt,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = create_loader(
        val_metadata,
        val_embeddings,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader_opt, val_loader

class ProteinDatasetT(Dataset):

    def __init__(self, X, y_reg, y_cls):

        self.X = [
            torch.as_tensor(x, dtype=torch.float32)
            for x in X
        ]

        self.y_reg = [
            torch.as_tensor(y, dtype=torch.float32)
            for y in y_reg
        ]

        self.y_cls = [
            torch.as_tensor(y, dtype=torch.long)
            for y in y_cls
        ]

        assert len(self.X) == len(self.y_reg) == len(self.y_cls), \
            "Number of proteins does not match!"

        for i, (x, yr, yc) in enumerate(
            zip(self.X, self.y_reg, self.y_cls)
        ):
            assert x.ndim == 2, f"Invalid embeddings for protein {i}"

            assert x.shape[0] == len(yr) == len(yc), \
                f"Residue mismatch in protein {i}"

        print("Proteins:", len(self.X))
        print("Total residues:", sum(len(x) for x in self.X))
        print("Embedding dimension:", self.X[0].shape[1])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.y_reg[idx],
            self.y_cls[idx]
        )


def collate_fn(batch):

    X, y_reg, y_cls = zip(*batch)

    lengths = torch.tensor(
        [len(x) for x in X],
        dtype=torch.long
    )

    X = pad_sequence(
        X,
        batch_first=True,
        padding_value=0.0
    )

    y_reg = pad_sequence(
        y_reg,
        batch_first=True,
        padding_value=0.0
    )

    y_cls = pad_sequence(
        y_cls,
        batch_first=True,
        padding_value=0
    )

    positions = torch.arange(X.shape[1]).unsqueeze(0)

    mask = positions < lengths.unsqueeze(1)

    return X, mask, y_reg, y_cls

def load_protein_data(metadata_dir, embeddings_dir):

    X = []
    y_reg = []
    y_cls = []
    protein_ids = []

    metadata_dir = Path(metadata_dir)
    embeddings_dir = Path(embeddings_dir)

    # Iterate over embedding files
    for npy_path in sorted(embeddings_dir.glob("*.npy")):

        # Extract protein ID
        protein_id = npy_path.name.split("_")[0]

        # Original CSV
        csv_path = metadata_dir / protein_id / f"{protein_id}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(
                f"CSV not found for {protein_id}: {csv_path}"
            )

        df = pd.read_csv(csv_path)
        embeddings = np.load(npy_path)

        # Extract labels
        reg = df["rmsf_z_value"].to_numpy(dtype=np.float32)
        cls = df["rmsf_label"].to_numpy(dtype=np.int64)

        # Check alignment
        if embeddings.shape[0] != len(reg):
            raise ValueError(
                f"Residue mismatch for {protein_id}: "
                f"{embeddings.shape[0]} embeddings, "
                f"{len(reg)} labels"
            )

        X.append(embeddings)
        y_reg.append(reg)
        y_cls.append(cls)
        protein_ids.append(protein_id)

    print(f"Loaded proteins: {len(X)}")
    print(f"Total residues: {sum(len(x) for x in X)}")

    return X, y_reg, y_cls, protein_ids


def create_transformer_loaders(
    model_options,
    metadata_dir,
    embeddings_dir,
    batch=4,
    val_size=0.2,
    random_state=42,
    split_file="transformer_split_ids.json"
):

    embeddings_dir = Path(embeddings_dir)
    split_file = Path(split_file)

    # Load development proteins
    X_train, y_reg_train, y_cls_train, train_ids = load_protein_data(
        metadata_dir,
        embeddings_dir / f"{model_options}_train"
    )

    # Load independent test proteins
    X_test, y_reg_test, y_cls_test, test_ids = load_protein_data(
        metadata_dir,
        embeddings_dir / f"{model_options}_test"
    )

    # Check protein uniqueness and independence
    assert len(train_ids) == len(set(train_ids)), \
        "Duplicate proteins in development set!"

    assert len(test_ids) == len(set(test_ids)), \
        "Duplicate proteins in test set!"

    assert set(train_ids).isdisjoint(set(test_ids)), \
        "Protein overlap between development and test sets!"

    # Train / Validation split

    if split_file.exists():

        # Reuse previously saved protein IDs
        with open(split_file, "r") as f:
            split_ids = json.load(f)

        train_protein_ids = set(split_ids["train"])
        val_protein_ids = set(split_ids["val"])

        # Verify that the saved split matches the current dataset
        assert train_protein_ids.isdisjoint(val_protein_ids), \
            "Protein overlap between training and validation!"

        assert train_protein_ids | val_protein_ids == set(train_ids), \
            "Saved split does not match development proteins!"

        assert set(split_ids["test"]) == set(test_ids), \
            "Saved test split does not match current test proteins!"

        # Recover indices from protein IDs
        train_idx = [
            i for i, pid in enumerate(train_ids)
            if pid in train_protein_ids
        ]

        val_idx = [
            i for i, pid in enumerate(train_ids)
            if pid in val_protein_ids
        ]

        print("Loaded existing protein split.")

    else:

        # Split development proteins into training and validation
        indices = np.arange(len(train_ids))

        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=random_state,
            shuffle=True
        )

        # Store protein IDs for reproducibility
        split_ids = {
            "train": [train_ids[i] for i in train_idx],
            "val": [train_ids[i] for i in val_idx],
            "test": list(test_ids)
        }

        split_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(split_file, "w") as f:
            json.dump(split_ids, f, indent=4)

        print(f"Protein split saved to: {split_file}")

    # Select proteins using their indices
    def select(items, indices):
        return [items[i] for i in indices]

    train_dataset = ProteinDatasetT(
        select(X_train, train_idx),
        select(y_reg_train, train_idx),
        select(y_cls_train, train_idx)
    )

    val_dataset = ProteinDatasetT(
        select(X_train, val_idx),
        select(y_reg_train, val_idx),
        select(y_cls_train, val_idx)
    )

    test_dataset = ProteinDatasetT(
        X_test,
        y_reg_test,
        y_cls_test
    )

    # Create dataloaders

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch,
        shuffle=False,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch,
        shuffle=False,
        collate_fn=collate_fn
    )

    # DATASET SUMMARY

    print("\nTRANSFORMER DATASET")

    for name, dataset in [
        ("Training", train_dataset),
        ("Validation", val_dataset),
        ("Test", test_dataset)
    ]:

        n_proteins = len(dataset)
        n_residues = sum(len(x) for x in dataset.X)

        print(
            f"{name}: "
            f"{n_proteins} proteins | "
            f"{n_residues} residues"
        )

    return train_loader, val_loader, test_loader


def plot_history(
    history,
    model_name,
    output_dir=None,
    best_epoch=None,
    cls_weight=1.0
):

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.5)
    )

    fig.suptitle(
        f"{model_name} - Training and Validation",
        fontsize=14,
        fontweight="bold"
    )

    # Training loss

    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Total loss",
        color="#D477A3",
        linewidth=2
    )

    axes[0].plot(
        epochs,
        history["train_loss_reg"],
        label="Regression loss",
        color="#A99AD6",
        linestyle="--",
        linewidth=2
    )

    axes[0].plot(
        epochs,
        np.array(history["train_loss_cls"]) * cls_weight,
        label="Weighted classification loss",
        color="#A8CDB5",
        linestyle="--",
        linewidth=2
    )

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Validation MSE

    axes[1].plot(
        epochs,
        history["val_mse"],
        color="#EE3A8C",
        linewidth=2
    )

    axes[1].set_title("Validation MSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Squared Error")

    # Validation metrics

    axes[2].plot(
        epochs,
        history["val_spearman"],
        label="Spearman",
        color="#00A6B2",
        linewidth=2
    )

    axes[2].plot(
        epochs,
        history["val_f1"],
        label="Macro F1",
        color="#D477A3",
        linewidth=2
    )

    axes[2].set_title("Validation Performance")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].legend()

    # Best epoch

    if best_epoch is not None:

        for ax in axes:
            ax.axvline(
                best_epoch,
                color="#A99AD6",
                linestyle=":",
                linewidth=1.5,
                label="Best epoch"
            )

    # Formating

    for ax in axes:
        ax.grid(
            alpha=0.2,
            linestyle="--"
        )

    plt.tight_layout()

    # Save figure

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
        )

        fig.savefig(
            output_dir / f"{filename}_history.png",
            dpi=300,
            bbox_inches="tight",
            transparent=True
        )

    plt.show()
    plt.close(fig)



def plot_classification_results(y_true, y_pred, model_name):

    # Convert to numpy arrays
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    # Class labels
    labels = [0, 1, 2]
    class_names = ["Low", "Medium", "High"]

    # Compute confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
        normalize="true"
    )

    # Compute recall for each class
    recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0
    )

    # Pastel colour palette
    colours = ["#F4A7B9", "#C5B3E6", "#A8DADC"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Confusion matrix
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap=sns.light_palette("#C5B3E6", as_cmap=True),
        vmin=0,
        vmax=1,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0]
    )

    axes[0].set_title(f"{model_name} - Confusion Matrix")
    axes[0].set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")

    # Recall plot
    bars = axes[1].bar(
        class_names,
        recall,
        color=colours,
        edgecolor="white"
    )

    axes[1].set_title(f"{model_name} - Recall by Class")
    axes[1].set_ylabel("Recall")
    axes[1].set_ylim(0, 1)

    for bar, value in zip(bars, recall):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center"
        )


        # Save figure

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
        )

        fig.savefig(
            output_dir / f"{filename}_class.png",
            dpi=300,
            bbox_inches="tight",
            transparent=True
        )
    
    plt.tight_layout()
    plt.show()

    return cm, recall
