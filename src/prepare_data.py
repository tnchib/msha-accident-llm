"""
Prepare the MSHA Accident Injuries data set for narrative classification.

Input : Accidents.zip (or the extracted Accidents.txt) from
        https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp  -> "Accident Injuries Data Set"
Output: data/processed/{train,train_full,val,test}.csv, labels.json, audit.md, figures/*.png

Task  : NARRATIVE (free text, <= 384 chars)  ->  CLASSIFICATION
        ("the circumstance that most directly contributed to the accident").
        Only the narrative is used as model input; the other coded fields
        (ACCIDENT_TYPE, INJURY_SOURCE, ...) are not inputs, to avoid leakage.

Split : temporal (train on earlier years, test on the most recent years), so the
        evaluation also measures robustness to drift in reporting over time.

Usage : python src/prepare_data.py --src Accidents.zip
"""
import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = {"", "?", "NO VALUE FOUND", "NOVALUEFOUND", "NULL", "NAN", "NONE"}
KEEP_COLS = ["DOCUMENT_NO", "CAL_YR", "ACCIDENT_DT", "CLASSIFICATION", "ACCIDENT_TYPE",
             "NARRATIVE", "COAL_METAL_IND", "DEGREE_INJURY", "MINING_EQUIP", "SUBUNIT"]


def read_msha(src: Path) -> pd.DataFrame:
    # The real file wraps every field in double quotes ("..."|"..."), so standard CSV quoting is used.
    kw = dict(sep="|", dtype=str, quoting=csv.QUOTE_MINIMAL, encoding="latin-1",
              on_bad_lines="warn", keep_default_na=False)
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
            with z.open(name) as f:
                df = pd.read_csv(io.TextIOWrapper(f, encoding="latin-1"), **{k: v for k, v in kw.items() if k != "encoding"})
    else:
        df = pd.read_csv(src, **kw)
    df.columns = [c.strip().upper() for c in df.columns]
    missing_cols = [c for c in ["NARRATIVE", "CLASSIFICATION", "CAL_YR"] if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Expected columns not found: {missing_cols}. Columns present: {list(df.columns)}")
    return df[[c for c in KEEP_COLS if c in df.columns]].copy()


def clean_text(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Accidents.zip or Accidents.txt")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--target", default="CLASSIFICATION", choices=["CLASSIFICATION", "ACCIDENT_TYPE"])
    ap.add_argument("--min_year", type=int, default=2011)
    ap.add_argument("--val_years", type=int, nargs="+", default=[2021, 2022])
    ap.add_argument("--test_from", type=int, default=2023, help="this year and later = test set")
    ap.add_argument("--min_class_count", type=int, default=300,
                    help="classes with fewer TRAIN examples are merged into OTHER")
    ap.add_argument("--min_chars", type=int, default=20)
    ap.add_argument("--cap_per_class", type=int, default=4000,
                    help="max training examples per class in train.csv (train_full.csv is uncapped)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    log = []
    say = lambda s="": (print(s), log.append(s))

    df = read_msha(Path(args.src))
    say(f"# MSHA data audit\n\nSource: `{Path(args.src).name}`  \nTarget: `{args.target}`\n")
    say(f"- Raw rows: {len(df):,}")

    df["year"] = pd.to_numeric(df["CAL_YR"], errors="coerce")
    df["text"] = clean_text(df["NARRATIVE"])
    df["label"] = clean_text(df[args.target]).str.upper()

    n0 = len(df)
    df = df[df["year"] >= args.min_year]
    say(f"- Rows from {args.min_year} onward: {len(df):,} (dropped {n0 - len(df):,} older/undated)")

    n0 = len(df)
    df = df[~df["label"].isin(MISSING)]
    say(f"- Dropped {n0 - len(df):,} rows with missing/invalid label")

    n0 = len(df)
    df = df[df["text"].str.len() >= args.min_chars]
    say(f"- Dropped {n0 - len(df):,} rows with narrative < {args.min_chars} chars")

    # Duplicates: identical narratives. Conflicting labels on identical text are label noise -> drop all copies.
    df["norm"] = df["text"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
    lab_per_text = df.groupby("norm")["label"].nunique()
    conflicted = set(lab_per_text[lab_per_text > 1].index)
    n0 = len(df)
    df = df[~df["norm"].isin(conflicted)].drop_duplicates("norm")
    say(f"- Removed {n0 - len(df):,} duplicate narratives "
        f"({len(conflicted):,} distinct texts had conflicting labels and were dropped entirely)")

    # Temporal split
    df["split"] = np.where(df["year"] >= args.test_from, "test",
                  np.where(df["year"].isin(args.val_years), "val", "train"))
    train_years = sorted(df.loc[df["split"] == "train", "year"].unique().astype(int))
    if not train_years:
        raise SystemExit("No training rows — check --min_year / --val_years / --test_from")
    say(f"- Split: train {train_years[0]}–{train_years[-1]}, val {args.val_years}, test {args.test_from}+")

    # Rare classes -> OTHER (decided on TRAIN counts only)
    tr_counts = df.loc[df["split"] == "train", "label"].value_counts()
    rare = sorted(tr_counts[tr_counts < args.min_class_count].index.tolist())
    unseen = sorted(set(df["label"]) - set(tr_counts.index))
    df.loc[df["label"].isin(rare + unseen), "label"] = "OTHER"
    say(f"- Merged {len(rare)} rare classes (< {args.min_class_count} train examples) "
        f"and {len(unseen)} classes unseen in train into OTHER")
    if rare:
        say("  - Merged: " + "; ".join(f"{r} ({tr_counts[r]})" for r in rare))

    classes = sorted(df["label"].unique())
    label2id = {c: i for i, c in enumerate(classes)}
    df["label_id"] = df["label"].map(label2id)

    cols = ["DOCUMENT_NO", "year", "text", "label", "label_id"]
    cols = [c for c in cols if c in df.columns]
    train_full = df[df["split"] == "train"]
    # Capped training set: keeps all of each small class, samples big classes down (same set for every model)
    rng = np.random.default_rng(args.seed)
    keep_idx = []
    for _, idx in train_full.groupby("label").groups.items():
        idx = np.asarray(idx)
        keep_idx.extend(rng.choice(idx, size=min(len(idx), args.cap_per_class), replace=False))
    train = train_full.loc[keep_idx].sample(frac=1, random_state=args.seed)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    for name, d in [("train", train), ("train_full", train_full), ("val", val), ("test", test)]:
        d[cols].to_csv(out / f"{name}.csv", index=False)
    json.dump({"classes": classes, "label2id": label2id, "target": args.target,
               "merged_into_other": rare + unseen,
               "args": {**vars(args), "src": Path(args.src).name, "out": str(args.out)}},
              open(out / "labels.json", "w"), indent=2)

    say(f"\n## Split sizes\n\n| split | rows |\n|---|---|")
    for name, d in [("train (capped)", train), ("train_full", train_full), ("val", val), ("test", test)]:
        say(f"| {name} | {len(d):,} |")

    dist = pd.DataFrame({
        "train_full": train_full["label"].value_counts(),
        "train": train["label"].value_counts(),
        "val": val["label"].value_counts(),
        "test": test["label"].value_counts(),
    }).fillna(0).astype(int).sort_values("train_full", ascending=False)
    dist["test_%"] = (100 * dist["test"] / max(dist["test"].sum(), 1)).round(1)
    say(f"\n## Class distribution ({len(classes)} classes)\n")
    say(dist.to_markdown() if hasattr(dist, "to_markdown") else dist.to_string())
    dist.to_csv(out / "class_distribution.csv")

    lens = df["text"].str.len()
    words = df["text"].str.split().str.len()
    say(f"\n## Narrative length\n\n- chars: mean {lens.mean():.0f}, median {lens.median():.0f}, "
        f"95th pct {lens.quantile(.95):.0f}, max {lens.max()}")
    say(f"- words: mean {words.mean():.0f}, 95th pct {words.quantile(.95):.0f} "
        f"(~1.3 tokens/word -> max_len 128 tokens covers almost all)")
    say(f"- Narratives longer than the documented 384-char limit: {(lens > 384).mean():.1%}")

    say("\n## Rows per year\n")
    say(df.groupby(["year", "split"]).size().unstack(fill_value=0).astype(int).to_string())

    say("\n## Example narratives\n")
    for c in classes[:8]:
        ex = train[train["label"] == c]["text"].head(1).tolist()
        if ex:
            say(f"- **{c}**: {ex[0][:200]}")

    (out / "audit.md").write_text("\n".join(log), encoding="utf-8")

    # Summary figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(classes))))
    dist["train_full"][::-1].plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("Training narratives (before capping)")
    ax.set_title(f"MSHA {args.target}: class distribution (train {train_years[0]}–{train_years[-1]})")
    fig.tight_layout(); fig.savefig(out / "figures" / "class_distribution.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    df.groupby(["year", "split"]).size().unstack(fill_value=0).plot.bar(stacked=True, ax=ax, width=0.85)
    ax.set_ylabel("Narratives"); ax.set_xlabel("Year"); ax.set_title("Temporal split")
    fig.tight_layout(); fig.savefig(out / "figures" / "temporal_split.png", dpi=200); plt.close(fig)
    print(f"\nWrote {out}/ (train/val/test CSVs, labels.json, audit.md, figures/)")


if __name__ == "__main__":
    main()
