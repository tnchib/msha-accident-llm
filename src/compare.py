"""
Compare evaluated runs side by side (run evaluate.py on each run first).

    python src/compare.py --runs results/tfidf_lr results/gpt2_last_block results/qwen05_lora --out results/comparison

Writes: comparison.csv / comparison.md (headline table), mcnemar.csv (pairwise paired tests on
the same test narratives), macro_f1.png (with 95% bootstrap CIs), coverage_risk.png (all runs).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def mcnemar(y, a, b):
    """Exact McNemar test on discordant pairs: did model B fix more errors than it introduced?"""
    ca, cb = a == y, b == y
    b_fixes = int((~ca & cb).sum())      # A wrong, B right
    b_breaks = int((ca & ~cb).sum())     # A right, B wrong
    n = b_fixes + b_breaks
    p = binomtest(b_fixes, n, 0.5).pvalue if n else 1.0
    return b_fixes, b_breaks, p


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/comparison")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.runs]

    rows, preds = [], {}
    for r in runs:
        m = json.load(open(r / "metrics.json"))
        d95 = next((d for d in m["deferral"] if d["target_accuracy"] == 0.95), {})
        rows.append({
            "run": r.name,
            "test macro-F1": m["test_macro_f1"],
            "95% CI": f"{m['test_macro_f1_95ci'][0]:.3f}–{m['test_macro_f1_95ci'][1]:.3f}",
            "test accuracy": m["test_accuracy"],
            "ECE (calibrated)": m["test_ece_after_calibration"],
            "auto-handled @95% acc": d95.get("test_coverage_auto"),
            "trainable params": m.get("trainable_params"),
            "latency ms (bs=1)": m.get("latency_ms_per_narrative_bs1"),
            "peak VRAM MB": m.get("peak_vram_mb"),
            "train time s": m.get("train_time_s"),
        })
        rows[-1]["n test"] = len(np.load(r / "test_pred.npy"))
        idx = np.load(r / "test_idx.npy")
        preds[r.name] = dict(zip(idx.tolist(), zip(np.load(r / "test_pred.npy").tolist(),
                                                     np.load(r / "outputs.npz")["y_test"].tolist())))
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(df.round(3).to_markdown(index=False))
    print(df.round(3).to_string(index=False))

    mc = []
    for A, B in itertools.combinations(preds, 2):
        common = sorted(set(preds[A]) & set(preds[B]))      # paired test only on narratives both models scored
        y = np.array([preds[A][i][1] for i in common])
        pa, pb = (np.array([preds[M][i][0] for i in common]) for M in (A, B))
        fixes, breaks, p = mcnemar(y, pa, pb)
        mc.append({"A": A, "B": B, "n paired": len(common), "B fixes (A wrong, B right)": fixes,
                   "B breaks (A right, B wrong)": breaks, "p_value": p})
    mc = pd.DataFrame(mc)
    mc.to_csv(out / "mcnemar.csv", index=False)
    print("\nPaired McNemar tests (test set):\n", mc.to_string(index=False))

    fig, ax = plt.subplots(figsize=(1.4 * len(runs) + 2, 3.5))
    ci = [json.load(open(r / "metrics.json"))["test_macro_f1_95ci"] for r in runs]
    f1 = df["test macro-F1"].values
    ax.bar(df["run"], f1, yerr=[f1 - np.array(ci)[:, 0], np.array(ci)[:, 1] - f1], capsize=4, color="#4C72B0")
    ax.set_ylabel("Test macro-F1"); ax.set_ylim(0, 1); ax.set_title("Macro-F1 with 95% bootstrap CI")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); fig.tight_layout()
    fig.savefig(out / "macro_f1.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for r in runs:
        cr = pd.read_csv(r / "coverage_risk.csv")
        ax.plot(cr["coverage"], cr["accuracy"], "o-", ms=3, label=r.name)
    ax.set_xlabel("Coverage (share of reports auto-classified)")
    ax.set_ylabel("Accuracy on auto-classified reports")
    ax.set_title("Accuracy vs. coverage (rest deferred to a human)")
    ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(out / "coverage_risk.png", dpi=200); plt.close(fig)
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
