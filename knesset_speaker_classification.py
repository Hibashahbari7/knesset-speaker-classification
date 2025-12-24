import re
import json
import random
import numpy as np
from collections import Counter, defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils import shuffle

random.seed(42)
np.random.seed(42)

META_SPEAKERS = {
    "רישום פרלמנטרי",
    "חברי הכנסת"
}

SPEAKER_ALIASES = {
    # reuven rivlin variants
    "ראובן ריבלין": "ראובן ריבלין",
    "ר' ריבלין": "ראובן ריבלין",
    "רובי ריבלין": "ראובן ריבלין",

    # avraham burg variants
    "א' בורג": "א' בורג",
    "אברהם בורג": "א' בורג",
}

#step 1
def normalize_speaker(speaker):
    # maps speaker variants to a canonical name
    return SPEAKER_ALIASES.get(speaker, speaker)


def iter_jsonl(path):
    # reads the jsonl file line by line
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_speakers(corpus_path):
    #counts number of sentences per speaker
    speaker_counter = Counter()
    for obj in iter_jsonl(corpus_path):
        speaker = obj.get("speaker_name")
        if speaker:
            speaker_counter[speaker] += 1
    return speaker_counter


def get_top_two_speakers(speaker_counts):
    # top 2 non-system speakers
    filtered = Counter({
        speaker: count
        for speaker, count in speaker_counts.items()
        if speaker not in META_SPEAKERS
    })
    return filtered.most_common(2)


def map_speaker_to_label(speaker, first_speaker, second_speaker):
    if speaker == first_speaker:
        return "first"
    elif speaker == second_speaker:
        return "second"
    else:
        return "other"

def build_step1_datasets(corpus_path, first_speaker, second_speaker):
    x_binary, y_binary = [], []
    x_multi, y_multi = [], []
    for obj in iter_jsonl(corpus_path):
        raw_speaker = obj.get("speaker_name")
        sentence = obj.get("sentence_text")
        if not raw_speaker or not sentence:
            continue
        speaker = normalize_speaker(raw_speaker)
        label = map_speaker_to_label(speaker, first_speaker, second_speaker)

        #binary: keep only first/second
        if label in {"first", "second"}:
            x_binary.append(sentence)
            y_binary.append(label)

        #multi: first/second/other
        x_multi.append(sentence)
        y_multi.append(label)
    return (x_binary, y_binary), (x_multi, y_multi)


#step 2

def downsample_binary(X, y, seed=42):
    # balances binary classes by random down-sampling
    random.seed(seed)
    groups = defaultdict(list)

    for sent, label in zip(X, y):
        groups[label].append(sent)

    min_size = min(len(groups["first"]), len(groups["second"]))

    X_balanced, y_balanced = [], []
    for label in ["first", "second"]:
        sampled = random.sample(groups[label], min_size)
        X_balanced.extend(sampled)
        y_balanced.extend([label] * min_size)

    return X_balanced, y_balanced


def downsample_multi(X, y, seed=42):
    # balances multi classes by random down-sampling
    random.seed(seed)
    groups = defaultdict(list)

    for sent, label in zip(X, y):
        groups[label].append(sent)

    min_size = min(len(groups["first"]),
                   len(groups["second"]),
                   len(groups["other"]))

    X_balanced, y_balanced = [], []
    for label in ["first", "second", "other"]:
        sampled = random.sample(groups[label], min_size)
        X_balanced.extend(sampled)
        y_balanced.extend([label] * min_size)

    return X_balanced, y_balanced


#step 3.1
def build_tfidf_vectorizer():
    # tf-idf bow for hebrew senteso nces
    return TfidfVectorizer(
        lowercase=False,             # keep original text
        token_pattern=r"(?u)\b\w+\b" # simple word tokens
    )

def vectorize_tfidf(X_train, X_test=None):
    # fit on train, transform train/test
    vec = build_tfidf_vectorizer()
    X_train_vec = vec.fit_transform(X_train)

    if X_test is None:
        return vec, X_train_vec

    X_test_vec = vec.transform(X_test)
    return vec, X_train_vec, X_test_vec


#step 3.2
def extract_custom_features(sentence):
    # builds custom style/content features (no bow)
    length_chars = len(sentence)
    num_words = len(sentence.split())
    num_punct = len(re.findall(r"[.,!?;:]", sentence))
    has_question = int("?" in sentence)
    has_exclamation = int("!" in sentence)
    return [length_chars, num_words, num_punct, has_question, has_exclamation]


def build_custom_features_from_sentences(X):
    # creates feature matrix from sentences only
    raw_features= np.array([extract_custom_features(s) for s in X])
    scaler=StandardScaler()
    #return scaled features
    return scaler.fit_transform(raw_features)



#step 4
# runs 5-fold cross validation and prints classification report
def run_cv_report(task_name, feat_name, model_name, model, X, y):
    # creates stratified cv splits (keeps class balance)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # predicts labels using cross validation
    y_pred = cross_val_predict(model, X, y, cv=cv)

    # prints evaluation metrics
    print("=" * 80)
    print(f"{task_name} | {feat_name} | {model_name}")
    print(classification_report(y, y_pred, digits=3))


# trains and evaluates all models for both tasks and feature types
def step4_train_and_evaluate(
    Xb_tfidf, yb_bal,
    Xm_tfidf, ym_bal,
    Xb_custom, Xm_custom,
    first_speaker, second_speaker
):
    # knn classifier with k=5
    knn = KNeighborsClassifier(n_neighbors=5)

    # logistic regression for binary task
    logreg_bin = LogisticRegression(
        max_iter=1000,
        solver="liblinear"
    )

    # logistic regression for multi-class task
    logreg_multi = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
    )

    # print label meaning
    print(f"first = {first_speaker}")
    print(f"second = {second_speaker}")
    print("labels: binary -> {first, second} | multi -> {first, second, other}")

    # binary classification
    run_cv_report("binary", "tf-idf", "knn", knn, Xb_tfidf, yb_bal)
    run_cv_report("binary", "tf-idf", "logreg", logreg_bin, Xb_tfidf, yb_bal)
    run_cv_report("binary", "custom", "knn", knn, Xb_custom, yb_bal)
    run_cv_report("binary", "custom", "logreg", logreg_bin, Xb_custom, yb_bal)

    # multi-class classification
    run_cv_report("multi", "tf-idf", "knn", knn, Xm_tfidf, ym_bal)
    run_cv_report("multi", "tf-idf", "logreg", logreg_multi, Xm_tfidf, ym_bal)
    run_cv_report("multi", "custom", "knn", knn, Xm_custom, ym_bal)
    run_cv_report("multi", "custom", "logreg", logreg_multi, Xm_custom, ym_bal)

#step 5
# reads a txt file, one sentence per line
def read_sentences_txt(path):
    sentences = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            sentences.append(s)
    return sentences


# writes predicted labels, one per line (no empty lines)
def write_results_txt(path, labels):
    with open(path, "w", encoding="utf-8") as f:
        for lab in labels:
            f.write(f"{lab}\n")


# trains a tf-idf + logistic regression model on the 3-class task
def train_text_only_model(X_train, y_train):
    # tf-idf bow vectorizer
    vec = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b")

    # vectorize training sentences
    X_vec = vec.fit_transform(X_train)

    # logistic regression classifier
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="auto")
    clf.fit(X_vec, y_train)

    return vec, clf


# predicts labels for new sentences using the trained model
def predict_sentences(vec, clf, sentences):
    X_new = vec.transform(sentences)
    return clf.predict(X_new)


def step5_classify_file(input_txt_path, output_txt_path, Xm_bal, ym_bal):
    # train on the balanced multi-class dataset (first/second/other)
    vec, clf = train_text_only_model(Xm_bal, ym_bal)

    # read input sentences and predict labels
    sentences = read_sentences_txt(input_txt_path)
    preds = predict_sentences(vec, clf, sentences)

    # write predictions to output file
    write_results_txt(output_txt_path, preds)


if __name__ == "__main__":
    corpus_path = "knesset_corpus.jsonl"  # path to the corpus file

    speaker_counts = count_speakers(corpus_path)  # counts sentences per speaker
    (first_speaker, _), (second_speaker, _) = get_top_two_speakers(speaker_counts)  # selects top 2 speakers

    (Xb, yb), (Xm, ym) = build_step1_datasets(corpus_path, first_speaker, second_speaker)  # builds datasets

    print("first:", first_speaker)   # prints first speaker
    print("second:", second_speaker) # prints second speaker
    print("binary sizes:", len(Xb), len(yb))  # checks binary dataset size
    print("multi sizes:", len(Xm), len(ym))   # checks multi-class dataset size

    Xb_bal, yb_bal = downsample_binary(Xb, yb)
    Xm_bal, ym_bal = downsample_multi(Xm, ym)

    print("binary before:", Counter(yb))
    print("binary after:", Counter(yb_bal))

    print("multi before:", Counter(ym))
    print("multi after:", Counter(ym_bal))

    #shuffle for cross validation
    Xb_bal, yb_bal = shuffle(Xb_bal, yb_bal, random_state=42)
    Xm_bal, ym_bal = shuffle(Xm_bal, ym_bal, random_state=42)


    vec_bin, Xb_tfidf = vectorize_tfidf(Xb_bal)  # binary features
    vec_mul, Xm_tfidf = vectorize_tfidf(Xm_bal)  # multi features

    print("binary tfidf shape:", Xb_tfidf.shape)
    print("multi tfidf shape:", Xm_tfidf.shape)

    Xb_custom = build_custom_features_from_sentences(Xb_bal)
    Xm_custom = build_custom_features_from_sentences(Xm_bal)

    step4_train_and_evaluate(
        Xb_tfidf, yb_bal,
        Xm_tfidf, ym_bal,
        Xb_custom, Xm_custom,
        first_speaker, second_speaker
    )

    step5_classify_file(
        input_txt_path="knesset_sentences.txt",
        output_txt_path="classification_results.txt",
        Xm_bal=Xm_bal,
        ym_bal=ym_bal
    )


