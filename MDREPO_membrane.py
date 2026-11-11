import requests
import pandas as pd

#url = 'https://mdrepo.org/api/v1/simulation_list?limit=100&offset=1700&search=membrane&ordering=-id'

base_url = "http://mdrepo.org/api/v1/simulation_list"

# MDRepo search parameters for membrane proteins
params = {
    "limit": 100,
    "offset": 0,
    "ordering": "-id",
    "search": "membrane"}

first_page = requests.get(
    base_url,
    params=params).json()

total = first_page["count"]

# Iterate through all result pages
results = []
for offset in range(0, total, 100):
    params["offset"] = offset

    data = requests.get(
        base_url,
        params=params
    ).json()
    for sim in data["results"]:

        pdb_info = sim.get("pdb")

        if not pdb_info:
            print(f"Sense PDB: {sim['slug']}")
            continue

        pdb_id = pdb_info.get("pdb_id")

        if not pdb_id:
            print(f"PDB buit: {sim['slug']}")
            continue
        results.append({
            "mdrepo_id": sim["slug"],
            "pdb_id": pdb_info["pdb_id"].upper(),
            "mdrepo_internal_id": sim["id"],
            "uniprot": ";".join(
                u["uniprot_id"]
                for u in sim.get("uniprot", [])
            )
        })

# Results DataFrame
df = pd.DataFrame(results)
print(f'Entries for membrane proteins: {len(df["mdrepo_id"])}')
print(f'Entries for membrane unique proteins: {df["mdrepo_id"].nunique()}')
print(df.head(20))

# Export results to csv
df.to_csv("mdrepo_membrane_proteins.csv", index=False)


