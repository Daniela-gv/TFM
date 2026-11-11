embeddings = load_embeddings(
    "data",
    "saprot_seqstruct"
)

(
    X_train,
    X_test,
    y_reg_train,
    y_reg_test,
    y_cls_train,
    y_cls_test
) = prepare_train_test_data(
    embeddings,
    all_df,
    split_info
)