import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForMaskedLM
from sklearn.metrics import f1_score, accuracy_score, mean_squared_error, matthews_corrcoef
from sklearn.utils.class_weight import compute_class_weight
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit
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


def generate_embeddings(
    df: pd.DataFrame,
    model_config: dict,
    tokenizer,
    model,
    output_dir: Path,
    force_recompute: bool = False,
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
            f"{embedding_name}_{split}.npy"
    )

    # Load cached embeddings if available

    if embedding_file.exists() and not force_recompute:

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

    # Reconstruct protein sequence

    sequence = "".join(
        df[sequence_column]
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

    embeddings = (
        outputs.hidden_states[-1][0]
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    print(
        f"Generated embeddings: "
        f"{embeddings.shape}"
    )

    # Save embeddings

    np.save(
        embedding_file,
        embeddings
    )

    print(
        f"Saved embeddings to "
        f"{embedding_file}"
    )

    return embeddings




def load_embeddings(
    output_dir,
    embedding_name
):
    """
    Load embeddings from disk.
    """

    return np.load(
        Path(output_dir) / f"{embedding_name}.npy"
    )


def prepare_train_test_data(
    embeddings,
    metadata,
    split_info
):
    """
    Create train/test datasets from embeddings and metadata.

    Parameters
    ----------
    embeddings : np.ndarray
        Embedding matrix of shape
        (n_residues, embedding_dim).

    metadata : pandas.DataFrame
        DataFrame containing protein identifiers
        and target variables.

    split_info : dict
        Train/test protein split information.

    Returns
    -------
    tuple
        X_train, X_test,
        y_reg_train, y_reg_test,
        y_cls_train, y_cls_test
    """

    train_ids = set(split_info["train"])
    test_ids = set(split_info["test"])

    train_mask = metadata["protein_id"].isin(train_ids)
    test_mask = metadata["protein_id"].isin(test_ids)

    X_train = embeddings[train_mask.values]
    X_test = embeddings[test_mask.values]

    y_reg = metadata["rmsf_value"].to_numpy(
        dtype=np.float32
    )

    y_cls = metadata["rmsf_label"].to_numpy(
        dtype=np.int32
    )

    y_reg_train = y_reg[train_mask.values]
    y_reg_test = y_reg[test_mask.values]

    y_cls_train = y_cls[train_mask.values]
    y_cls_test = y_cls[test_mask.values]

    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    assert len(X_train) == len(y_reg_train)
    assert len(X_test) == len(y_reg_test)

    assert len(X_train) == len(y_cls_train)
    assert len(X_test) == len(y_cls_test)

    return (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_cls_train,
        y_cls_test
    )




