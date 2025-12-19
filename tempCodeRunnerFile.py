    Xm_custom = build_custom_features_from_sentences(Xm_bal)

    step4_train_and_evaluate(
        Xb_tfidf, yb_bal,
        Xm_tfidf, ym_bal,
        Xb_custom, Xm_custom,
        first_speaker, second_speaker
    )

    step5_classify_file(
        input_txt_path="txt.sentences_knesset",
        output_txt_path="txt.results_classification",
        Xm_bal=Xm_bal,
        ym_bal=ym_bal
    )