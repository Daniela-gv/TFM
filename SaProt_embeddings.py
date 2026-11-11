from utils import generate_embeddings, save_embeddings, load_embeddings


MODEL_CONFIG = {
    "saprot_seq": {
        "embedding_name": "saprot_seq_embeddings",
        "checkpoint": "westlake-repl/SaProt_35M_AF2_seqOnly",
        "sequence_column": "AA_seq_only"
    },
    "saprot_struct": {
        "embedding_name": "saprot_struct_embeddings",
        "checkpoint": "westlake-repl/SaProt_35M_AF2",
        "sequence_column": "combined_tokens"
    }
}

config = MODEL_CONFIG["saprot_seq"]
tokenizer = AutoTokenizer.from_pretrained(
    config["checkpoint"])
model = AutoModelForMaskedLM.from_pretrained(
    config["checkpoint"])
embeddings = generate_embeddings(
    df=train_df,
    sequence_column=config["sequence_column"],
    tokenizer=tokenizer,
    model=model,
    device=device
)

config = MODEL_CONFIG["saprot_seq"]
tokenizer = AutoTokenizer.from_pretrained(
    config["checkpoint"])
model = AutoModelForMaskedLM.from_pretrained(
    config["checkpoint"])
embeddings = generate_embeddings(
    df,
    config["sequence_column"],
    tokenizer,
    model,
    device
)