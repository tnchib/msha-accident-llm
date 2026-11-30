"""
Build the compact analytics table used by the app's dashboard and assistant (all years, 2000-present).

    python src/build_analytics_table.py --src data/raw/Accidents.zip --out data/processed

Writes data/processed/analytics.csv.gz and analytics_meta.json (latest accident date, so partial
years can be flagged). Counts are report counts, not rates (no exposure/hours-worked denominator).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from prepare_data import read_msha

MISSING = {"", "?", "NO VALUE FOUND"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import prepare_data
    prepare_data.KEEP_COLS = prepare_data.KEEP_COLS + ["DAYS_LOST", "NO_INJURIES"]
    df = read_msha(Path(a.src))
    t = pd.DataFrame({
        "doc_no": df["DOCUMENT_NO"].str.strip(),
        "date": pd.to_datetime(df["ACCIDENT_DT"], format="%m/%d/%Y", errors="coerce"),
        "year": pd.to_numeric(df["CAL_YR"], errors="coerce"),
        "category": df["CLASSIFICATION"].str.strip().str.upper(),
        "mine_type": df["COAL_METAL_IND"].str.strip().map({"C": "Coal", "M": "Metal/Nonmetal"}),
        "degree_injury": df["DEGREE_INJURY"].str.strip(),
        "subunit": df["SUBUNIT"].str.strip(),
        "days_lost": pd.to_numeric(df.get("DAYS_LOST"), errors="coerce"),
    })
    t.loc[t.category.isin(MISSING), "category"] = "UNKNOWN"
    t["fatal"] = t.degree_injury.str.upper().eq("FATALITY")
    t = t.dropna(subset=["year"]).astype({"year": int})
    t.to_csv(out / "analytics.csv.gz", index=False, compression="gzip")
    meta = {"rows": len(t), "first_year": int(t.year.min()), "last_year": int(t.year.max()),
            "latest_accident_date": str(t.date.max().date()),
            "note": "Counts are reports to MSHA, not injury rates (no hours-worked denominator)."}
    json.dump(meta, open(out / "analytics_meta.json", "w"), indent=2)
    print(meta)


if __name__ == "__main__":
    main()
