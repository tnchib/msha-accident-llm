"""
Experiment A: traditional baseline. TF-IDF (word 1-2 grams + char 3-5 grams) + Logistic Regression.

    python src/baseline_tfidf.py --data data/processed --out results/tfidf_lr
    python src/baseline_tfidf.py --data data/processed --out results/tfidf_lr_full --train_file train_full.csv
"""
import argparse
import joblib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/tfidf_lr")
    ap.add_argument("--train_file", default="train.csv")
    ap.add_argument("--C", type=float, default=4.0)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr, va, te = (pd.read_csv(data / f) for f in (a.train_file, "val.csv", "test.csv"))
    n_classes = len(json.load(open(data / "labels.json"))["classes"])

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000, sublinear_tf=True)
    clf = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced")

    t0 = time.time()
    Xtr = hstack([word.fit_transform(tr.text), char.fit_transform(tr.text)]).tocsr()
    clf.fit(Xtr, tr.label_id)
    train_time = time.time() - t0

    feats = lambda s: hstack([word.transform(s), char.transform(s)]).tocsr()

    def logits(texts):
        p = np.zeros((len(texts), n_classes))
        p[:, clf.classes_] = clf.predict_proba(feats(texts))
        return np.log(np.clip(p, 1e-12, 1))

    lv, lt = logits(va.text), logits(te.text)

    sample = te.text.tolist()[:300]
    t0 = time.perf_counter()
    for s in sample:
        clf.predict_proba(feats([s]))
    lat = 1000 * (time.perf_counter() - t0) / len(sample)
    t0 = time.perf_counter(); clf.predict_proba(feats(te.text)); thr = len(te) / (time.perf_counter() - t0)

    np.savez_compressed(out / "outputs.npz", logits_val=lv, logits_test=lt,
                        y_val=va.label_id.values, y_test=te.label_id.values)
    json.dump({"model": "TF-IDF (word+char) + LogisticRegression", "mode": "classical",
               "train_file": a.train_file, "n_train": len(tr),
               "trainable_params": int(clf.coef_.size + clf.intercept_.size), "total_params": int(clf.coef_.size),
               "train_time_s": round(train_time, 1), "latency_ms_per_narrative_bs1": round(lat, 2),
               "throughput_narratives_per_s": round(thr, 1), "peak_vram_mb": 0, "device": "cpu"},
              open(out / "meta.json", "w"), indent=2)
    classes = json.load(open(data / "labels.json"))["classes"]
    joblib.dump({"word": word, "char": char, "clf": clf, "classes": classes}, out / "model.joblib", compress=3)
    print(f"done: {out}  (train {train_time:.0f}s, {lat:.2f} ms/narrative)")


if __name__ == "__main__":
    main()
