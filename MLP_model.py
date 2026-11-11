from utils import prepare_data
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


device = 'cuda' if torch.cuda.is_available() else 'cpu'

data_folder = Path(Path.cwd().parent / "new_database")
data = prepare_data(data_folder)

train_df = data["train_df"]
test_df = data["test_df"]

tokenizer = AutoTokenizer.from_pretrained("westlake-repl/SaProt_35M_AF2_seqOnly")
saprot = AutoModelForMaskedLM.from_pretrained("westlake-repl/SaProt_35M_AF2_seqOnly")
saprot.eval()
saprot.to(device)

all_df = pd.concat([train_df, test_df], ignore_index=True)

train_ids =set(train_df["protein_id"])
test_ids = set(test_df["protein_id"])

train_mask = all_df["protein_id"].isin(train_ids)
test_mask = all_df["protein_id"].isin(test_ids)

seq = "#".join(train_df["residue"])
tokens = tokenizer.tokenize(seq)

inputs = tokenizer(seq, return_tensors="pt", add_special_tokens=False)
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    outputs = saprot(**inputs, output_hidden_states = True)

last_hidden = outputs["last_hidden_state"][0]

embbedings = last_hidden.cpu().numpy()
print(len(all_df))
print(embeddings.shape)

X_train = embbedings[train_mask.values]
X_test = embbedings[test_mask.values]

# labels
y_reg = np.array(all_df["rmsf_value"], dtype=np.float32)
y_reg_train = y_reg[train_mask.value]
y_reg_test = y_reg[test_mask.value]

y_cls = np.array(all_df["rmsf_label"], dtype=np.int32)
y_cls_train = y_cls[train_mask.value]
y_cls_test = y_cls[test_mask.value]

assert len(X_train) == len(y_reg_train)
assert len(X_test) == len(y_reg_test)
assert len(X_train) == len(y_cls_train)
assert len(X_test) == len(y_cls_test)

class ResidueDataset(Dataset):
    def __init__(self, X, y_reg, y_cls):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_reg = torch.tensor(y_reg, dtype=torch.float32)
        self.y_cls = torch.tensor(y_cls, dtype=torch.int32)

        print("X:",len(self.X))
        print("y_reg:",len(self.y_reg))
        print("y_cls:",len(self.y_cls))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_reg[idx], self.y_cls[idx]

train_loader = DataLoader(ResidueDataset(X_train, y_reg_train, y_cls_train), batch_size=32, shuffle=False)
test_loader = DataLoader(ResidueDataset(X_test, y_reg_test, y_cls_test), batch_size=32)








