from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import zscore
import MDAnalysis as mda
from MDAnalysis.analysis import align
from MDAnalysis.analysis.rms import RMSF
from Bio.SeqUtils import seq1
from foldseek_util import get_struc_seq
from multiprocessing import Pool, cpu_count
from collections import Counter
import time
import tempfile
import subprocess
from Bio.Align import PairwiseAligner



# PDB preprocessing
def process_pdb(input_pdb, output_pdb):
    """
    Replaces non-standard residue names with standard amino acid codes
    in ATOM and HETATM records of a PDB file.

    :param input_pdb: Input PDB file.
    :param output_pdb: Output PDB file.
    :return: Path to the cleaned PDB file.
    """
    # Standardize non-canonical residue names
    replacements = {
        "HSD": "HIS",
        "HSE": "HIS",
        "HSP": "HIS",
        "CYX": "CYS",
        "MSE": "MET"
    }

    with open(input_pdb, "r") as inp, open(output_pdb, "w") as out:
        for line in inp:
            # Process coordinate records and preserve END record
            if line.startswith("ATOM", "HETATM", "END"):
                # Replace non-standard residue names
                if line.startswith("ATOM", "HETATM"):
                    res = line[17:20]
                    if res in replacements:
                        line = line[:17] + replacements[res] + line[20:]
                out.write(line)

    return output_pdb


def fix_chain_ids(pdb_file, chain_id = "A"):
    """
    Adds missing chain identifiers to a PDB file.
    :param pdb_file: Input PDB file.
    :param chain_id: Chain identifier to assign.
    :return:
    """
    # Read PDB file
    with open(pdb_file, "r") as inp:
        lines = inp.readlines()

    changed = False
    new_lines = []

    # Check ATOM and HETATM records for missing chain IDs
    for line in lines:
        if line.startswith("ATOM", "HETATM") and len(line) >= 22:
            # Assign a chain ID if the field is empty
            if line[21].strip() == "":
                line = line[:21] + chain_id + line[22:]
                changed = True
        new_lines.append(line)

    # Overwrite the file only if modifications were made
    if changed:
        with open(pdb_file, "w") as out:
            out.writelines(new_lines)
            print(f"Added missing chain IDs to: {pdb_file}")

    else:
        print(f"No missing chain IDs found. File unchanged: {pdb_file}")

# RMSF calculation
def rmsf_calc(gro, xtc):
    """
    Calculates RMSF from a molecular dynamics trajectory.

    :param gro: GRO structure file containing the initial structure
                of the molecular system.
    :param xtc: XTC trajectory file containing the simulation trajectory.
    :return: DataFrame containing residue number (resid_num),
             residue name (resid_name), RMSF values (rmsf_value),
             and RMSF classification labels (rmsf_label).
    """

    try:
        # Load structure and trajectory files
        u_traj = mda.Universe(gro, xtc, in_memory=True)

        average = align.AverageStructure(u_traj, u_traj, select='protein and name CA',
                                         ref_frame=0).run()
        ref = average.results.universe
        aligner = align.AlignTraj(u_traj, ref,   select = 'protein and name CA', in_memory = True).run()

        # Select Cα atoms from the protein
        calphas = u_traj.select_atoms('protein and name CA')

        # Calculate residue RMSF using Cα atoms
        rmsfer = RMSF(calphas, verbose=True).run()

        # Assign RMSF classification labels
        bins = np.percentile(zscore(rmsfer.results.rmsf), [33,66])

        # Create output DataFrame with RMSF results
        df_rmsf = pd.DataFrame({
            "resid_num": calphas.resnums,
            "resid_name": [seq1(aa) for aa in calphas.resnames],
            "rmsf_value": zscore(rmsfer.results.rmsf),
            "rmsf_label": np.digitize(zscore(rmsfer.results.rmsf), bins)
        })
        # Filter out ambiguous residues ('X')
        df_rmsf = df_rmsf.query("resid_name != 'X' ")

        return df_rmsf

    except Exception as e:
        print(f"\n ERROR in {Path(gro)}")
        print(e)
        raise


# Extract structural sequence information using Foldseek
def win_to_wsl(path):
    path = str(path)

    return (
        path
        .replace("C:", "/mnt/c")
        .replace("\\", "/")
    )

def get_struc_seq(
    foldseek,
    path,
    chains=None,
    process_id=0,
    plddt_mask=False,
    foldseek_verbose=False
):

    path = str(path)

    assert os.path.exists(path), (
        f"PDB file not found: {path}"
    )

    seq_dict = {}

    with tempfile.TemporaryDirectory() as tmpdir:

        tmp_pdb_win = os.path.join(
            tmpdir,
            f"tmp_{process_id}.pdb"
        )

        tmp_tsv_win = os.path.join(
            tmpdir,
            f"tmp_{process_id}.tsv"
        )

        tmp_pdb_wsl = win_to_wsl(tmp_pdb_win)
        tmp_tsv_wsl = win_to_wsl(tmp_tsv_win)

        subprocess.run(
            [
                "wsl",
                "cp",
                win_to_wsl(path),
                tmp_pdb_wsl
            ],
            check=True
        )

        cmd = [
            "wsl",
            foldseek,
            "structureto3didescriptor",
            "--threads", "1",
            "--chain-name-mode", "1",
            tmp_pdb_wsl,
            tmp_tsv_wsl
        ]

        if not foldseek_verbose:
            cmd.insert(3, "-v")
            cmd.insert(4, "0")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print(result.stderr)
            raise RuntimeError(
                "Foldseek execution failed"
            )

        if not os.path.exists(tmp_tsv_win):
            raise RuntimeError(
                "Foldseek did not generate output"
            )

        name = os.path.basename(path)


        with open(tmp_tsv_win) as f:

            for line in f:

                desc, seq, struc_seq = (
                    line.split("\t")[:3]
                )

                name_chain = desc.split(" ")[0]

                chain = (
                    name_chain
                    .replace(name, "")
                    .split("_")[-1]
                )

                if chains is None or chain in chains:

                    combined = "".join([
                        aa + st.lower()
                        for aa, st in zip(
                            seq,
                            struc_seq
                        )
                    ])

                    seq_dict[chain] = (
                        seq,
                        struc_seq,
                        combined
                    )

    return seq_dict


def get_structure_fsk(file_pdb):
    """
    Extracts residue-level structural tokens from a protein structure
    using Foldseek and generates sequence, structure, and combined
    sequence-structure representations.

    Parameters
    file_pdb : str
        Path to the input PDB structure file.
    Returns
    tuple
        residues : list
            Amino acid sequence excluding unknown residues ('X').
        struct_tokens : list
            Foldseek structural alphabet tokens.
        combined_tokens : list
            Residue-structure token pairs.
    """
    # Protein identifier derived from the PDB filename
    protein_id = (Path(file_pdb).parent.name)
    print(protein_id)

    try:
        # Generate Foldseek structural sequence from the PDB structure

        fs_seq = get_struc_seq(
            "/home/daniela/foldseek/bin/foldseek",
            str(file_pdb),
            plddt_mask=False
        )

        # Lists to store amino acid residues, structural tokens,
        # and combined sequence-structure tokens
        residues = []
        struct_tokens = []
        combined_tokens = []

        # Process each chain independently
        for chain in fs_seq.keys():

            # Retrieve amino acid sequence and Foldseek structural sequence
            preseq, prefoldseek_seq, _ = fs_seq[chain]

            # Check that both sequences have the same length
            if len(preseq) != len(prefoldseek_seq):
                print("Warning: unequal length")

            # Iterate through residue and structural token pairs
            for s, fs in zip(preseq, prefoldseek_seq):

                # Skip unknown residues labeled as 'X'
                if s != "X":
                    residues.append(s)

                    # Store structural token
                    struct_tokens.append(fs)

                    # Create combined residue-structure token
                    combined_tokens.append(s + fs.lower())

        #return residues, struct_tokens, combined_tokens
        return pd.DataFrame({
            "resid_name": residues,
            "struct_tokens": struct_tokens,
            "combined_tokens": combined_tokens,
            "AA_seq_only": [r + "#" for r in residues]
        })

    except Exception as e:
        # Report the protein causing the error and propagate exception
        print(f"Error on protein {protein_id}: {e}")
        raise



def process_folder(folder):
    """
    Process a single protein directory.

    For a given protein, the function:
    1. Calculates residue RMSF values from the MD trajectory.
    2. Extracts Foldseek structural annotations from the PDB structure.
    3. Merges both datasets.
    4. Saves the final annotated RMSF table as a CSV file.

    Parameters
    folder : pathlib.Path
        Path to the protein directory containing the trajectory
        and structure files.

    Returns
    str
        "done" if processing completed successfully,
        "skipped" if the output file already exists,
        "error" if an unexpected file-related issue occurs.
    """

    # Protein identifier derived from the folder name
    protein_id = folder.stem

    # Output CSV file
    output_file = folder / f"{protein_id}.csv"

    # Skip processing if results already exist
    # if output_file.is_file():
    #     print(f"Output file already exists: {output_file}")
    #     return "skipped"

    try:
        # Input files
        gro_file = (
            folder / "full.gro"
            if (folder / "full.gro").exists()
            else folder / "minimal.gro"
        )

        xtc_file = (
            folder / "full.xtc"
            if (folder / "full.xtc").exists()
            else folder / "minimal.xtc"
        )

        pdb_file = (
            folder / "full.pdb"
            if (folder / "full.pdb").exists()
            else folder / "minimal.pdb"
        )
        print(protein_id)

        # Calculate residue-level RMSF values
        rmsf_df = rmsf_calc(gro_file, xtc_file)

        # Add protein identifier to all rows
        rmsf_df.insert(0, "protein_id", protein_id)
        #print(rmsf_df.head())

        # Extract Foldseek sequence-structure annotations
        foldseek_df = get_structure_fsk(pdb_file)
        rmsf_df = rmsf_df.reset_index(drop=True)
        foldseek_df = foldseek_df.reset_index(drop=True)

        if foldseek_df.empty:
            print(f"{protein_id}: empty Foldseek output")
            return "foldseek_empty"
        #
        # print(
        #     protein_id,
        #     len(rmsf_df),
        #     len(foldseek_df)
        # )

        for i, (a, b) in enumerate(
                zip(
                    rmsf_df["resid_name"],
                    foldseek_df["resid_name"]
                )
        ):
            if a != b:
                print(i, a, b)
                break
        n = min(len(rmsf_df), len(foldseek_df))

        # print(
        #     (rmsf_df["resid_name"].iloc[:n]
        #      == foldseek_df["resid_name"].iloc[:n]
        #      ).all()
        # )
        seq_rmsf = "".join(rmsf_df["resid_name"])
        seq_fold = "".join(foldseek_df["resid_name"])

        aligner = PairwiseAligner()
        aligner.mode = "global"

        alignment = aligner.align(seq_rmsf, seq_fold)[0]

        # print(alignment.aligned)

        rmsf_blocks, fold_blocks = alignment.aligned

        keep_rmsf = []
        keep_fold = []

        for r_block, f_block in zip(rmsf_blocks, fold_blocks):
            r_start, r_end = r_block
            f_start, f_end = f_block

            keep_rmsf.extend(range(r_start, r_end))
            keep_fold.extend(range(f_start, f_end))

        rmsf_aligned = (
            rmsf_df
            .iloc[keep_rmsf]
            .reset_index(drop=True)
        )

        foldseek_aligned = (
            foldseek_df
            .iloc[keep_fold]
            .reset_index(drop=True)
        )
        assert (len(rmsf_aligned) == len(foldseek_aligned))

        assert (
                rmsf_aligned["resid_name"]
                == foldseek_aligned["resid_name"]
        ).all(), f"{protein_id}: Aligned lenght mismatch"

        if len(keep_rmsf) == 0:
            raise ValueError(
                f"{protein_id}: alignment failed"
            )

        print(
            protein_id,
            len(rmsf_df),
            len(foldseek_df),
            "->",
            len(rmsf_aligned)
        )

        rmsf_df = rmsf_aligned.reset_index(drop=True)
        foldseek_df = foldseek_aligned.reset_index(drop=True)

        # Annotate each residue with Foldseek-derived structural information

        assert rmsf_df.index.equals(
            foldseek_df.index
        ), "Index mismatch"

        assert (
                rmsf_df["resid_name"]
                == foldseek_df["resid_name"]
        ).all()

        assert len(rmsf_df) == len(foldseek_df)

        assert len(rmsf_df) == len(foldseek_df), \
            f"Length mismatch: {len(rmsf_df)} != {len(foldseek_df)}"

        assert (rmsf_df["resid_name"] == foldseek_df["resid_name"]).all(), \
            "AA mismatch between RMSF and FoldSeek"

        print(len(rmsf_df))
        print(len(foldseek_df))

        print(rmsf_df.index[:10])
        print(foldseek_df.index[:10])


        foldseek_cols = [
            c for c in foldseek_df.columns
            if c != "resid_name"
        ]

        rmsf_df[foldseek_cols] = (
            foldseek_df[foldseek_cols]
            .to_numpy()
        )

        assert (
                rmsf_df.isna().sum().sum() == 0
        ), "NaN detected before writing CSV"

        # Save results
        rmsf_df.to_csv(output_file, index=False)
        return "done"

    except Exception as e:
        print(
        f"\nERROR a {protein_id}: "
        f"{type(e).__name__}: {e}"
        )

        return "error"


def write_rmsf_csv(root):
    """
    Process all protein folders within the root directory and
    generate RMSF annotation files in parallel.

    Parameters
    root : pathlib.Path
        Root directory containing one subfolder per protein.

    Returns
    None
    """
    # Select protein folders that do not yet have an output CSV
    folders = [
        f for f in root.iterdir()
        if f.is_dir()
           #and not (f / f"{f.name}.csv").is_file()
    ]

    # Use up to 6 worker processes to balance throughput and resource usage
    n_proc = min(cpu_count(), 6)

    # Process folders in parallel
    with Pool(n_proc) as pool:
        results = pool.map(process_folder, folders)

    # Summarize processing outcomes
    summary = Counter(results)
    print(dict(summary))



if __name__ == "__main__":

    root = Path(
        Path.cwd().parent,
        "new_database"
    )

    write_rmsf_csv(root)

