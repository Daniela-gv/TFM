import requests
import pandas as pd

url = "https://search.rcsb.org/rcsbsearch/v2/query"

# api rcsb membrane proteins search
query = {
  "query": {
    "type": "group",
    "logical_operator": "or",
    "nodes": [
      {
        "type": "terminal",
        "service": "text",
        "parameters": {
          "attribute": "rcsb_polymer_entity_annotation.type",
          "operator": "exact_match",
          "value": "PDBTM"
        }
      },
      {
        "type": "terminal",
        "service": "text",
        "parameters": {
          "attribute": "rcsb_polymer_entity_annotation.type",
          "operator": "exact_match",
          "value": "MemProtMD"
        }
      },
      {
        "type": "terminal",
        "service": "text",
        "parameters": {
          "attribute": "rcsb_polymer_entity_annotation.type",
          "operator": "exact_match",
          "value": "OPM"
        }
      },
      {
        "type": "terminal",
        "service": "text",
        "parameters": {
          "attribute": "rcsb_polymer_entity_annotation.type",
          "operator": "exact_match",
          "value": "mpstruc"
        }
      }
    ]
  },
  "return_type": "entry",
  "request_options": {
    "return_all_hits": True
    }
}

response = requests.post(url, json=query)
data = response.json()

# PDB IDs of the retrieved entries
pdb_ids = [item["identifier"].upper() for item in data["result_set"]]

print(f"Entries for membrane proteins: {len(pdb_ids)}")
print(f"Entries for membrane unique proteins: {len(set(pdb_ids))}")
print(pdb_ids[:20])

df = pd.DataFrame({ 'pdb_id' : pdb_ids })
print(df.head())
# Export results to csv
df.to_csv("rcsb_membrane_proteins.csv", index=False)


