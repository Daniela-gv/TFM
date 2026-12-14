import MDAnalysis as mda
import pandas as pd
import numpy as np
from pathlib import Path

# CONFIGURATION

base_dir = Path(
        "C:/Users/danie/Documents/CSIC/TFM/new_database/MDR00045698"
)

protein_id = "MDR00045698"

csv_path = base_dir / f"{protein_id}.csv"
pdb_path = base_dir / "minimal.pdb"

# Difference between PDB and CSV residue numbering
RESID_OFFSET = 30


# LOAD DATA

df = pd.read_csv(csv_path)

required_columns = [
    "resid_num",
    "rmsf_z_value",
    "rmsf_label"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")


# Ensure each residue has only one entry
if df["resid_num"].duplicated().any():
    raise ValueError("Duplicated residue IDs found in CSV")

df = df.set_index("resid_num")

# Load PDB
u = mda.Universe(str(pdb_path))
prot = u.select_atoms("protein")

print("\nCSV residue IDs:")
print(df.index.tolist())

print("\nPDB residue IDs:")
print(prot.residues.resids.tolist())

print("\nFirst CSV residue:", df.index.min())
print("First PDB residue:", prot.residues.resids.min())

# Automatically calculate residue numbering offset
RESID_OFFSET = int(
    prot.residues.resids[0] - df.index[0]
)

print(f"Detected residue offset: {RESID_OFFSET}")

# 3. CHECK RESIDUE CORRESPONDENCE

csv_resids = set(df.index + RESID_OFFSET)
pdb_resids = set(prot.residues.resids)

matching = csv_resids & pdb_resids

missing_in_pdb = sorted(csv_resids - pdb_resids)
missing_in_csv = sorted(pdb_resids - csv_resids)

print("\n========== RESIDUE ALIGNMENT ==========")

print(f"CSV residues: {len(df)}")
print(f"PDB residues: {len(prot.residues)}")
print(f"Matching residues: {len(matching)}")

print("\nCSV residues not found in PDB:")
print(missing_in_pdb)

print("\nPDB residues without CSV data:")
print(missing_in_csv)

if missing_in_pdb:
    raise ValueError(
        "Some CSV residues cannot be mapped to the PDB"
    )


# GENERATE PDB WITH FLEXIBILITY CLASSES


print("\n========== FLEXIBILITY CLASSES ==========")

# -1 identifies residues without RMSF classification
prot.tempfactors = -1.0

for res in prot.residues:

    csv_resid = res.resid - RESID_OFFSET

    if csv_resid in df.index:

        label = df.loc[csv_resid, "rmsf_label"]

        res.atoms.tempfactors = float(label)

output_labels = base_dir / "rmsf_label_corrected.pdb"

prot.write(str(output_labels))

print(f"Saved: {output_labels}")

# GENERATE PDB WITH NORMALISED RMSF

print("\n========== NORMALISED RMSF ==========")

# Calculate offset to avoid negative B-factors
offset = max(0.0, -df["rmsf_z_value"].min())

df["rmsf_shifted"] = df["rmsf_z_value"] + offset

# Initialise unassigned residues with a sentinel value
prot.tempfactors = -1.0

for res in prot.residues:

    csv_resid = res.resid - RESID_OFFSET

    if csv_resid in df.index:

        value = df.loc[csv_resid, "rmsf_shifted"]

        res.atoms.tempfactors = float(value)

output_rmsf = base_dir / "rmsf_z_corrected.pdb"

prot.write(str(output_rmsf))

print(f"Saved: {output_rmsf}")

print(f"\nApplied z-score offset: {offset:.4f}")

print(
    "Original z-score range:",
    df["rmsf_z_value"].min(),
    df["rmsf_z_value"].max()
)

print(
    "Shifted z-score range:",
    df["rmsf_shifted"].min(),
    df["rmsf_shifted"].max()
)

# SUMMARY

print("\n========== SUMMARY ==========")

print(f"Protein: {protein_id}")
print(f"Mapped residues: {len(matching)}")
print(f"Unassigned PDB residues: {len(missing_in_csv)}")

print("\nGenerated files:")
print(output_labels.name)
print(output_rmsf.name)

print("\nDone!")