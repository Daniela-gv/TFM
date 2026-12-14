from utils import create_transformer_loaders
from Transformer_model import *
from pathlib import Path

metadata_dir = Path.cwd().parent / "new_database"
embeddings_dir = Path.cwd()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Transformer darta
train_loader, val_loader, test_loader = create_transformer_loaders(
    model_options="saprot_struct",
    metadata_dir=metadata_dir,
    embeddings_dir=embeddings_dir,
    batch=4,
    split_file=embeddings_dir / "transformer_split_ids.json"
)

# Check input dimensions

print("Train proteins:", len(train_loader.dataset))
print("Validation proteins:", len(val_loader.dataset))
print("Test proteins:", len(test_loader.dataset))

X, mask, y_reg, y_cls = next(iter(train_loader))

print("Input:", X.shape)
print("Mask:", mask.shape)
print("Regression targets:", y_reg.shape)
print("Classification targets:", y_cls.shape)


# Initialise Transformer

model = RMSFTransformer(
    input_dim=X.shape[-1]
).to(device)

model.eval()

with torch.no_grad():
    pred_reg, pred_cls = model(
        X.to(device),
        mask.to(device)
    )

print("Regression predictions:", pred_reg.shape)
print("Classification predictions:", pred_cls.shape)