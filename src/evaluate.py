"""
Shared evaluation for every model (TF-IDF, GPT-2, Qwen-LoRA, zero-shot).

Every training script writes   results/<run>/outputs.npz   with
    logits_val, logits_test  (n x C, unnormalised scores or log-probs)
    y_val, y_test            (int labels)
and results/<run>/meta.json  (model name, trainable params, latency, VRAM, train time ...)

    python src/evaluate.py --run results/tfidf_lr --data data/processed

Produces results/<run>/metrics.json, per_class.csv, confusion_matrix.png,
reliability.png, coverage_risk.csv/.png.

Decision rules (temperature, deferral threshold) are fitted on validation data only and then
applied unchanged to the test set, so test numbers are never tuned on test data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


# Metrics
def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def bootstrap_ci(y, p, fn=macro_f1, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    stats = [fn(y[s], p[s]) for s in (rng.choice(idx, len(idx)) for _ in range(n))]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def fit_temperature(logits_val, y_val):
    """Temperature scaling (Guo et al., 2017): one scalar T minimising validation NLL."""
    def nll(t):
        return -log_softmax(logits_val / t, axis=1)[np.arange(len(y_val)), y_val].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def coverage_risk(probs, y):
    """Sort by confidence; for each coverage level report accuracy / macro-F1 on the auto-handled part."""
    order = np.argsort(-probs.max(1))
    pred = probs.argmax(1)
    rows = []
    for cov in np.linspace(0.1, 1.0, 19):
        k = max(1, int(round(cov * len(y))))
        s = order[:k]
        rows.append({"coverage": round(cov, 3), "threshold": float(probs.max(1)[order[k - 1]]),
                     "accuracy": accuracy_score(y[s], pred[s]), "macro_f1": macro_f1(y[s], pred[s])})
    return pd.DataFrame(rows)


def deferral_policy(probs_val, y_val, probs_test, y_test, target_acc):
    """Pick the lowest confidence threshold whose validation accuracy on accepted cases >= target.
    Cases below threshold are deferred to a human reviewer. Report what that does on the test set."""
    conf_v, pred_v = probs_val.max(1), probs_val.argmax(1)
    best = None
    for t in np.unique(np.quantile(conf_v, np.linspace(0, 0.99, 199))):   # ascending -> max coverage first
        m = conf_v >= t
        if m.sum() >= 20 and (pred_v[m] == y_val[m]).mean() >= target_acc:
            best = float(t)
            break
    if best is None:
        return {"target_accuracy": target_acc, "threshold": None, "note": "target not reachable on val"}
    conf_t, pred_t = probs_test.max(1), probs_test.argmax(1)
    m = conf_t >= best
    return {"target_accuracy": target_acc, "threshold": best,
            "test_coverage_auto": float(m.mean()), "test_deferred_to_human": float(1 - m.mean()),
            "test_accuracy_auto": float((pred_t[m] == y_test[m]).mean()) if m.any() else None,
            "test_macro_f1_auto": float(macro_f1(y_test[m], pred_t[m])) if m.any() else None}


# Main
def evaluate(run_dir: Path, data_dir: Path, target_accs=(0.90, 0.95)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = json.load(open(data_dir / "labels.json"))["classes"]
    o = np.load(run_dir / "outputs.npz")
    lv, lt, yv, yt = o["logits_val"].astype(np.float64), o["logits_test"].astype(np.float64), o["y_val"], o["y_test"]
    meta = json.load(open(run_dir / "meta.json")) if (run_dir / "meta.json").exists() else {}

    pv, pt = lv.argmax(1), lt.argmax(1)
    T = fit_temperature(lv, yv)
    prob_v_raw, prob_t_raw = softmax(lv, 1), softmax(lt, 1)
    prob_v, prob_t = softmax(lv / T, 1), softmax(lt / T, 1)

    lo, hi = bootstrap_ci(yt, pt)
    m = {
        "run": run_dir.name, **{k: meta[k] for k in meta if k in (
            "model", "mode", "trainable_params", "total_params", "train_time_s",
            "latency_ms_per_narrative_bs1", "throughput_narratives_per_s", "peak_vram_mb", "device")},
        "val_macro_f1": macro_f1(yv, pv), "val_accuracy": accuracy_score(yv, pv),
        "test_macro_f1": macro_f1(yt, pt), "test_macro_f1_95ci": [lo, hi],
        "test_accuracy": accuracy_score(yt, pt),
        "test_weighted_f1": f1_score(yt, pt, average="weighted", zero_division=0),
        "temperature": T,
        "test_ece_before_calibration": ece(prob_t_raw, yt), "test_ece_after_calibration": ece(prob_t, yt),
        "deferral": [deferral_policy(prob_v, yv, prob_t, yt, a) for a in target_accs],
    }
    json.dump(m, open(run_dir / "metrics.json", "w"), indent=2)
    np.save(run_dir / "test_pred.npy", pt)
    np.save(run_dir / "test_idx.npy", o["test_idx"] if "test_idx" in o.files else np.arange(len(yt)))

    rep = classification_report(yt, pt, labels=range(len(classes)), target_names=classes,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(3).to_csv(run_dir / "per_class.csv")

    cm = confusion_matrix(yt, pt, labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(0.55 * len(classes) + 3, 0.5 * len(classes) + 2.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    short = [c[:28] for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(classes)), short, fontsize=7)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (MSHA coder)")
    ax.set_title(f"{run_dir.name}: test confusion matrix (row-normalised)")
    fig.colorbar(im, fraction=0.03); fig.tight_layout()
    fig.savefig(run_dir / "confusion_matrix.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for probs, lab in [(prob_t_raw, "before"), (prob_t, f"after (T={T:.2f})")]:
        conf, corr = probs.max(1), probs.argmax(1) == yt
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
        xs = [conf[idx == b].mean() for b in range(10) if (idx == b).any()]
        ys = [corr[idx == b].mean() for b in range(10) if (idx == b).any()]
        ax.plot(xs, ys, "o-", label=f"{lab}, ECE={ece(probs, yt):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title("Reliability (test)"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(run_dir / "reliability.png", dpi=200); plt.close(fig)

    cr = coverage_risk(prob_t, yt)
    cr.to_csv(run_dir / "coverage_risk.csv", index=False)
    print(json.dumps({k: v for k, v in m.items() if k != "deferral"}, indent=2))
    for d in m["deferral"]:
        print("deferral:", d)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--data", default="data/processed")
    a = ap.parse_args()
    for r in a.run:
        evaluate(Path(r), Path(a.data))
