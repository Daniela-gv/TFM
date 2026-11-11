import pandas as pd
# MDRepo - pdb id classified as Membrane proteins
mdRepo = pd.read_csv("mdrepo_membrane_proteins.csv")
print(f'MDRepo entries for membrane proteins: {mdRepo.shape[0]}')
# PDB id annotated as membrane protein by at least one relevant external resource
# ["PDBTM", "MemProtMD", "OPM", "mpstruc"]
rcsb = pd.read_csv("rcsb_membrane_proteins.csv")
print(f'RCSB entries for membrane proteins: {rcsb.shape[0]}')

final_id = mdRepo[mdRepo['pdb_id'].isin(rcsb['pdb_id'])]
print(f'Entries for membrane proteins: {len(final_id)}')

missing = mdRepo[~mdRepo['pdb_id'].isin(rcsb['pdb_id'])]
print(f'# Numeber of proteins discarded because they were '
      f'not present in the RCSB-generated file: {missing.shape[0]}')
# 4AQR, 5GV0, 3TZA, 4DLD, 4Z7N, 4Z7O, 3S2V, 3FAT, 2P2A, 2F35, 2F34, 1VSO, 1SYI

final_id.to_csv("final_id.csv", index=False)

