from utils import generate_embeddings, prepare_data
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForMaskedLM


# 1. Crear split train/test

data_folder = Path(Path.cwd().parent, "new_database")

data = prepare_data(data_folder)

output_dir = Path.cwd()

train_df = data["train_df"]
test_df = data["test_df"]

MODEL_CONFIG = {
    "saprot_seq_train": {
        "embedding_name": "saprot_seq_train",
        "checkpoint": "westlake-repl/SaProt_35M_AF2_seqOnly",
        "sequence_column": "AA_seq_only"
    },
    "saprot_seq_test": {
        "embedding_name": "saprot_seq_test",
        "checkpoint": "westlake-repl/SaProt_35M_AF2_seqOnly",
        "sequence_column": "AA_seq_only"
    },
    "saprot_struct_train": {
        "embedding_name": "saprot_struct_train",
        "checkpoint": "westlake-repl/SaProt_35M_AF2",
        "sequence_column": "combined_tokens"
    },
    "saprot_struct_test": {
        "embedding_name": "saprot_struct_test",
        "checkpoint": "westlake-repl/SaProt_35M_AF2",
        "sequence_column": "combined_tokens"
    }
}


# Load sequence-only SaProt model

config = MODEL_CONFIG["saprot_seq_train"]

tokenizer = AutoTokenizer.from_pretrained(
    config["checkpoint"]
)

model = AutoModelForMaskedLM.from_pretrained(
    config["checkpoint"]
)

for split_name, df in {
    "saprot_seq_train": train_df,
    "saprot_seq_test": test_df,
}.items():

    config = MODEL_CONFIG[split_name]

    generate_embeddings(
        df=df,
        model_config=config,
        tokenizer=tokenizer,
        model=model,
        output_dir=output_dir,
    )


# Load structure-aware SaProt model

config = MODEL_CONFIG["saprot_struct_train"]

tokenizer = AutoTokenizer.from_pretrained(
    config["checkpoint"]
)

model = AutoModelForMaskedLM.from_pretrained(
    config["checkpoint"]
)

for split_name, df in {
    "saprot_struct_train": train_df,
    "saprot_struct_test": test_df,
}.items():

    config = MODEL_CONFIG[split_name]

    generate_embeddings(
        df=df,
        model_config=config,
        tokenizer=tokenizer,
        model=model,
        output_dir=output_dir,
    )