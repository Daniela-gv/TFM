from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from matplotlib.colors import LinearSegmentedColormap



# Load and merge all protein datasets
root = Path(Path.cwd().parent, "new_database")
print(root)

dfs = []

for folder in root.iterdir():

    csv_files = list(folder.glob("*.csv"))

    if not csv_files:
        continue

    df = pd.read_csv(csv_files[0])

    dfs.append(df)

protein_data = pd.concat(
    dfs,
    ignore_index=True
)


# Display dataset statistics
protein_data = protein_data.dropna(subset=["rmsf_z_value"])

print(
    f"NAs: {protein_data['rmsf_label'].isna().sum()}"
)
print(f"Proteins: {protein_data['protein_id'].nunique()}")
print(f"Residues: {len(protein_data)}")
print(
    protein_data["rmsf_label"].isna().sum()
)

# Define color palette for RMSF classes
palette = {
    0: "#F4E4EC",
    1: "#D7B4D0",
    2: "#A06AA7"
}

palette_list = list(palette.values())

sns.set_theme(style="whitegrid")
sns.set_palette(palette_list)

# Example RMSF profile for a single protein
df = pd.read_csv(f"{Path.cwd().parent}/new_database/MDR00104370/MDR00104370.csv")

plt.plot(df["resid_num"],
         df["rmsf_z_value"],
         color="#8A5F9E"
         )
plt.xlabel("Residue")
plt.ylabel("RMSF")
plt.tight_layout()
plt.show()
plt.savefig("RMSF_single_protein.png", dpi=200, bbox_inches="tight")

# Global RMSF distribution
plt.figure(figsize=(8, 4))

sns.histplot(
    protein_data,
    x="rmsf_z_value",
    bins=100,
    kde=True,
    color="#8A5F9E"
)

plt.xlabel("Normalised RMSF (z-score)")
plt.ylabel("Count")
plt.title("Distribution of normalised RMSF values")

plt.tight_layout()
plt.show()
plt.savefig("Global_RMSF_distribution.png", dpi=200, bbox_inches="tight")
plt.close()

# RMSF value distribution (boxplot)
plt.figure(figsize=(4, 6))

sns.boxplot(
    y=protein_data["rmsf_z_value"],
    color="#8A5F9E"
)

plt.ylabel("Normalised RMSF (z-score)")

plt.tight_layout()
#plt.savefig("boxplot_rmsf.png", dpi=100, bbox_inches="tight")
plt.close()
plt.show()

protein_lengths = (
    protein_data
    .groupby("protein_id")
    .size()
)

# Protein length distribution
plt.figure(figsize=(8, 4))

sns.histplot(
    protein_lengths,
    bins=30,
    color="#8A5F9E"
)

plt.xlabel("Protein length")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("protein_lenght_hist.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# RMSF class distribution for 10 randomly selected proteins
random_proteins = np.random.choice(
    protein_data["protein_id"].unique(),
    size=10,
    replace=False
)

fig, axes = plt.subplots(
    5,
    2,
    figsize=(14, 12)
)

for prot, ax in zip(
        random_proteins,
        axes.flatten()
):

    prot_df = protein_data[
        protein_data["protein_id"] == prot
    ]

    ax.scatter(
        prot_df["resid_num"],
        prot_df["rmsf_z_value"],
        c=prot_df["rmsf_label"].map(palette),
        s=15
    )

    ax.set_title(prot)
    ax.set_xlabel("Residue")
    ax.set_ylabel("Normalised RMSF (z-score)")

plt.tight_layout()
plt.savefig("class_distribution.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# RMSF distributions across classes
plt.figure(figsize=(7, 5))

sns.violinplot(
    data=protein_data,
    x="rmsf_label",
    y="rmsf_z_value",
    palette=palette,
    hue = "rmsf_label"
)

plt.xlabel("Class")
plt.ylabel("Normalised RMSF (z-score)")

plt.tight_layout()
plt.savefig("violin_plot.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# Class balance per protein
class_balance = (
    protein_data
    .groupby("protein_id")["rmsf_label"]
    .value_counts(normalize=True)
    .unstack()
)

print(class_balance.describe())

# Map class labels to descriptive names
names = {
    0: "low",
    1: "medium",
    2: "high"
}

protein_data["class_name"] = (
    protein_data["rmsf_label"]
    .map(names)
)

ct = pd.crosstab(
    protein_data["resid_name"],
    protein_data["class_name"]
)

# Amino acid enrichment by RMSF class
expected = (
    np.outer(
        ct.sum(axis=1),
        ct.sum(axis=0)
    )
    /
    ct.values.sum()
)

enrichment = np.log2(
    (ct + 1)
    /
    (expected + 1)
)

ordre = ["low", "medium", "high"]
enrichment = enrichment[ordre]

# Enrichment heatmap
plt.figure(figsize=(6, 8))

custom_cmap = LinearSegmentedColormap.from_list(
    "custom_rmsf",
    [
        "#F0DDEB",
        "#D2A8C9",
        "#FFFFFF",
        "#B58AC2",
        "#8A5F9E"
    ]
)

sns.heatmap(
    enrichment,
    cmap=custom_cmap,
    center=0,
    annot=True,
    fmt=".2f",
    cbar_kws={"label": "log2(obs/expected)"}
)

plt.xlabel("Class")
plt.ylabel("Amino acid")
plt.tight_layout()
plt.savefig("enrichment_aa.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# Amino acid composition across RMSF classes
(
    ct
    .div(ct.sum(axis=1), axis=0)
    .sort_values("high")
    .plot(
        kind="bar",
        stacked=True,
        figsize=(10, 5),
        color=[
            palette[0],
            palette[1],
            palette[2]
        ]
    )
)

plt.ylabel("Fraction")

plt.tight_layout()
plt.savefig("fraction.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# Chi-square test of independence
chi2, p, _, _ = chi2_contingency(ct)

print()
print("Chi-square test")
print(f"chi2 = {chi2:.2f}")
print(f"p = {p:.2e}")

# Summary statistics per protein
summary = (
    protein_data
    .groupby("protein_id")
    .agg(
        mean_rmsf=("rmsf_z_value", "mean"),
        max_rmsf=("rmsf_z_value", "max"),
        length=("resid_num", "max")
    )
)

print(
    summary.sort_values(
        "max_rmsf",
        ascending=False
    ).head(20)
)

# Identify global outliers (RMSF > 3)
upper = 3

global_outliers = protein_data[
    (protein_data["rmsf_z_value"] > upper)
]

# RMSF distribution with outlier threshold
print(f"Outliers globals: {len(global_outliers)}")
print(f"Percentatge: {100*len(global_outliers)/len(protein_data):.2f}%")
plt.figure(figsize=(5,6))

sns.boxplot(
    y=protein_data["rmsf_z_value"],
    color="#8A5F9E"
)

plt.title("Global RMSF distribution")
plt.show()

# Collect outliers for each protein
outlier_rows = []

for protein, prot_df in protein_data.groupby("protein_id"):

    upper = 3

    outliers = prot_df[
        (prot_df["rmsf_z_value"] > upper)
    ]

    outlier_rows.append(outliers)

protein_outliers = pd.concat(
    outlier_rows,
    ignore_index=True
)

print(
    f"Outliers per proteïna: "
    f"{len(protein_outliers)}"
)


(
    protein_outliers
    .groupby("protein_id")
    .size()
    .sort_values(ascending=False)
    .head(20)
)

# Percentage of outliers per protein
outlier_percentage = []

for protein, prot_df in protein_data.groupby("protein_id"):

    upper = 3

    n_out = (
        (prot_df["rmsf_z_value"] > upper)
    ).sum()

    outlier_percentage.append(
        {
            "protein_id": protein,
            "pct_outliers": 100 * n_out / len(prot_df)
        }
    )

outlier_percentage = pd.DataFrame(
    outlier_percentage
)

# Distribution of outlier percentages
plt.figure(figsize=(8,4))

sns.histplot(
    outlier_percentage["pct_outliers"],
    bins=10,
    color="#8A5F9E"
)

plt.xlabel("% outliers")
plt.ylabel("Proteins")
plt.savefig("outliers_perc.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# Top proteins with the highest proportion of outliers
bad_proteins = (
    outlier_percentage
    .sort_values(
        "pct_outliers",
        ascending=False
    )
    .head(10)
)

# RMSF profiles of proteins with the highest outlier percentages
print(bad_proteins)

fig, axes = plt.subplots(
    5,
    2,
    figsize=(14, 12)
)

for prot_b, ax_b in zip(bad_proteins["protein_id"][:10], axes.flatten()):

    prot_df = (
        protein_data[
            protein_data["protein_id"] == prot_b
        ]
        .sort_values("resid_num")
    )

    outliers_plt = prot_df[
        prot_df["rmsf_z_value"] > 3
    ]

    ax_b.plot(
        prot_df["resid_num"],
        prot_df["rmsf_z_value"],
        color="grey",
        linewidth=0.8
    )

    ax_b.scatter(
        outliers_plt["resid_num"],
        outliers_plt["rmsf_z_value"],
        color="crimson",
        s=15
    )

    ax_b.axhline(
        y=3,
        color="red",
        linestyle="--",
        alpha=0.5
    )

    ax_b.set_title(
        f"{prot_b} ({len(outliers_plt)} outliers)"
    )

plt.tight_layout()
plt.savefig("outliers_plots_perc.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()

# Proteins with the highest mean z-score RMSF values
top_proteins = (
    protein_data
    .sort_values(
        "rmsf_z_value",
        ascending=False
    )
    .head(10)
)

fig, axes = plt.subplots(
    5,
    2,
    figsize=(14, 12)
)

for prot_r, ax_r in zip(
    top_proteins["protein_id"],
    axes.flatten()
):

    prot_df_r = (
        protein_data[
            protein_data["protein_id"] == prot_r
        ]
        .sort_values("resid_num")
    )

    outliers_plt = prot_df_r[
        prot_df_r["rmsf_z_value"] > 3
    ]

    ax_r.plot(
        prot_df_r["resid_num"],
        prot_df_r["rmsf_z_value"],
        color="grey",
        linewidth=0.8
    )

    ax_r.scatter(
        outliers_plt["resid_num"],
        outliers_plt["rmsf_z_value"],
        color="crimson",
        s=15
    )

    ax_r.axhline(
        y=3,
        color="red",
        linestyle="--",
        alpha=0.5
    )

    ax_r.set_title(
        f"{prot_r} ({len(outliers_plt)} outliers)"
    )

plt.tight_layout()
plt.savefig("outliers_plots_max.png", dpi=200, bbox_inches="tight")
plt.close()
plt.show()


# Taula de contingència
ct = pd.crosstab(
    protein_data["struct_tokens"],
    protein_data["class_name"]   # low, medium, high
)

# Frequències esperades
expected = np.outer(
    ct.sum(axis=1),
    ct.sum(axis=0)
) / ct.values.sum()

expected = pd.DataFrame(
    expected,
    index=ct.index,
    columns=ct.columns
)

# Enrichment log2(obs/expected)
enrichment = np.log2(
    (ct + 1e-6) /
    (expected + 1e-6)
)
enrichment = enrichment.reindex(columns=ordre)

# Heatmap
custom_cmap = LinearSegmentedColormap.from_list(
    "custom_rmsf",
    [
        "#F0DDEB",
        "#D2A8C9",
        "#FFFFFF",
        "#B58AC2",
        "#8A5F9E"
    ]
)

plt.figure(figsize=(6, 10))

sns.heatmap(
    enrichment,
    cmap=custom_cmap,
    center=0,
    annot=True,
    fmt=".2f",
    cbar_kws={"label": "log2(obs/expected)"}
)

plt.xlabel("RMSF class")
plt.ylabel("Foldseek structural token")
plt.savefig("enrichment_fsk.png", dpi=200, bbox_inches="tight")
plt.tight_layout()
plt.show()
plt.close()

chi2, p, _, _ = chi2_contingency(ct)

print("\nChi-square test")
print(f"chi2 = {chi2:.2f}")
print(f"p = {p:.2e}")

(
    ct
    .div(ct.sum(axis=1), axis=0)
    .reindex(columns=ordre)
    .plot(
        kind="barh",
        stacked=True,
        figsize=(8, 7),
        color=[
            palette[0],
            palette[1],
            palette[2]
        ]
    )
)

plt.xlabel("Fraction")
plt.ylabel("Foldseek structural token")
plt.savefig("fsk_fraction.png", dpi=200, bbox_inches="tight")
plt.tight_layout()
plt.show()
plt.close()


token_summary = (
    protein_data
    .groupby("struct_tokens")
    .agg(
        n=("rmsf_z_value", "size"),
        median_z=("rmsf_z_value", "median"),
        mean_z=("rmsf_z_value", "mean"),
        q95_z=("rmsf_z_value", lambda x: x.quantile(0.95)),
        outlier_pct=("rmsf_z_value", lambda x: (x > 3).mean() * 100),
        extreme_pct=("rmsf_z_value", lambda x: (x > 5).mean() * 100),
    )
    .sort_values("median_z", ascending=False)
)

print(token_summary)


counts = protein_data["struct_tokens"].value_counts()

valid_tokens = counts[counts >= 50].index

protein_data_plot = protein_data[
    protein_data["struct_tokens"].isin(valid_tokens)
]


plt.figure(figsize=(8,6))

sns.barplot(
    data=token_summary.reset_index(),
    x="median_z",
    y="struct_tokens",
    color="#B58AC2"
)

plt.xlabel("Median RMSF z-score")
plt.ylabel("Foldseek token")
plt.tight_layout()
plt.savefig("fsk_median.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close()


extreme = protein_data[
    protein_data["rmsf_z_value"] > 5
]

(
    extreme["struct_tokens"]
    .value_counts(normalize=True)
    .sort_values(ascending=False)
)

protein_data["struct_tokens"]\
    .value_counts(normalize=True)