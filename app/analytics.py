"""
Approved analysis functions for the dashboard and the assistant.

The assistant's LLM never produces numbers itself: it only chooses one of these functions and its
arguments; pandas computes the answer from the MSHA records. Every result carries a deterministic
summary sentence, a table and a chart spec.
"""
import difflib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

FUNCTIONS = {
    "top_categories": "Most frequently reported accident categories. args: n, year | year_from+year_to, mine_type",
    "category_trend": "Yearly report counts for one category. args: category (required), year_from, year_to, mine_type",
    "count_reports": "Number of reports. args: category, year | year_from+year_to, mine_type, fatal_only",
    "compare_mine_types": "Category shares in coal vs metal/nonmetal mines. args: year | year_from+year_to, n",
    "fatalities_by_category": "Fatal accidents per category. args: n, year | year_from+year_to, mine_type",
}
ARG_TYPES = {"n": int, "year": int, "year_from": int, "year_to": int, "category": str,
             "mine_type": str, "fatal_only": bool}
ALLOWED_ARGS = {
    "top_categories": {"n", "year", "year_from", "year_to", "mine_type"},
    "category_trend": {"category", "year_from", "year_to", "mine_type"},
    "count_reports": {"category", "year", "year_from", "year_to", "mine_type", "fatal_only"},
    "compare_mine_types": {"year", "year_from", "year_to", "n"},
    "fatalities_by_category": {"n", "year", "year_from", "year_to", "mine_type"},
}

ALIASES = {  # everyday phrasing -> MSHA classification
    "HANDLING OF MATERIALS": ["handling of materials", "material handling", "handling materials", "lifting", "manual handling"],
    "SLIP OR FALL OF PERSON": ["slip or fall", "slips", "slip", "falls of person", "trips", "slip and fall", "fall of person"],
    "HANDTOOLS (NONPOWERED)": ["hand tools", "handtools", "hand tool", "handtool"],
    "MACHINERY": ["machinery", "machine", "machines"],
    "FALL OF ROOF OR BACK": ["roof fall", "fall of roof", "roof falls", "fall of back"],
    "POWERED HAULAGE": ["powered haulage", "haulage", "haul truck", "haul trucks", "truck", "trucks", "vehicle", "vehicles", "shuttle car"],
    "HOISTING": ["hoisting", "hoist", "elevator", "cage"],
    "ELECTRICAL": ["electrical", "electric", "electrocution", "shock"],
    "FIRE": ["fire", "fires", "burn incidents"],
    "ENTRAPMENT": ["entrapment", "trapped"],
    "STRIKING OR BUMPING": ["striking or bumping", "bumping", "striking"],
    "STEPPING OR KNEELING ON OBJECT": ["stepping or kneeling", "stepping", "kneeling"],
    "FALL OF FACE/RIB/PILLAR/SIDE/HIGHWALL": ["rib fall", "highwall", "fall of face", "rib", "pillar"],
    "IGNITION OR EXPLOSION OF GAS OR DUST": ["explosion of gas", "gas explosion", "dust explosion", "ignition", "methane"],
    "EXPLODING VESSELS UNDER PRESSURE": ["exploding vessels", "pressure vessel", "under pressure", "hose burst"],
    "DUST DISEASE OF LUNGS": ["dust disease", "black lung", "pneumoconiosis", "silicosis", "lung disease"],
    "DISORDERS (REPEATED TRAUMA)": ["repeated trauma", "hearing loss", "repetitive"],
    "DISORDERS (PHYSICAL AGENTS)": ["physical agents", "heat stress", "heat illness"],
    "FALLING/SLIDING/ROLLING MATERIALS": ["falling materials", "sliding materials", "rolling materials", "falling/sliding"],
    "NONPOWERED HAULAGE": ["nonpowered haulage", "non-powered haulage"],
    "EXPLOSIVES AND BREAKING AGENTS": ["explosives", "blasting"],
    "INUNDATION": ["inundation", "flooding", "flood"],
    "IMPOUNDMENT": ["impoundment"],
    "POISONING (TOXIC MATERIALS)": ["poisoning", "toxic"],
    "OCCUPATIONAL SKIN DISEASES": ["skin disease", "dermatitis"],
}


def nice(cat):
    """'SLIP OR FALL OF PERSON' -> 'Slip or fall of person'."""
    return cat[:1] + cat[1:].lower()


class Analytics:
    def __init__(self, data_dir: Path = DATA):
        self.df = pd.read_csv(data_dir / "analytics.csv.gz", parse_dates=["date"])
        self.meta = json.load(open(data_dir / "analytics_meta.json"))
        self.categories = sorted(c for c in self.df.category.unique() if c != "UNKNOWN")
        self.first_year, self.last_year = self.meta["first_year"], self.meta["last_year"]

    # Helpers
    def resolve_category(self, text):
        """Map free text ('electrical', 'slips', 'hand tools') to an MSHA classification, or None."""
        if not text:
            return None
        t = str(text).strip().upper()
        if t in self.categories:
            return t
        low = f" {str(text).lower()} "
        for cat, al in sorted(ALIASES.items(), key=lambda kv: -max(len(a) for a in kv[1])):
            if cat in self.categories and any(f" {a} " in low or low.strip() == a for a in sorted(al, key=len, reverse=True)):
                return cat
        m = difflib.get_close_matches(t, self.categories, n=1, cutoff=0.6)
        return m[0] if m else None

    def find_category_in_question(self, q):
        low = " " + re.sub(r"[^a-z0-9/\- ]", " ", q.lower()) + " "
        hits = []
        for cat, al in ALIASES.items():
            if cat not in self.categories:
                continue
            for a in al:
                if f" {a} " in low:
                    hits.append((len(a), cat))
        return max(hits)[1] if hits else None

    @staticmethod
    def resolve_mine_type(text):
        if not text:
            return None
        t = str(text).lower()
        if "coal" in t:
            return "Coal"
        if "metal" in t or "nonmetal" in t or "non-metal" in t or "m/nm" in t:
            return "Metal/Nonmetal"
        return None

    def _years(self, year=None, year_from=None, year_to=None):
        if year is not None:
            return int(year), int(year)
        return int(year_from or self.first_year), int(year_to or self.last_year)

    def _filter(self, year=None, year_from=None, year_to=None, mine_type=None, category=None, fatal_only=False):
        y0, y1 = self._years(year, year_from, year_to)
        d = self.df[(self.df.year >= y0) & (self.df.year <= y1)]
        if mine_type:
            d = d[d.mine_type == mine_type]
        if category:
            d = d[d.category == category]
        if fatal_only:
            d = d[d.fatal]
        return d, y0, y1

    def _period(self, y0, y1):
        p = str(y0) if y0 == y1 else f"{y0}–{y1}"
        if y1 >= self.last_year:
            p += f" (data to {self.meta['latest_accident_date']}; {self.last_year} is a partial year)"
        return p

    # Approved functions
    def top_categories(self, n=5, year=None, year_from=None, year_to=None, mine_type=None):
        d, y0, y1 = self._filter(year, year_from, year_to, mine_type)
        d = d[d.category != "UNKNOWN"]
        vc = d.category.value_counts()
        tab = pd.DataFrame({"category": vc.index[:n], "reports": vc.values[:n],
                            "share_%": (100 * vc.values[:n] / max(len(d), 1)).round(1)})
        where = f" in {mine_type.lower()} mines" if mine_type else ""
        lines = "; ".join(f"{i + 1}. {nice(r.category)} ({r.reports:,}, {r['share_%']}%)" for i, r in tab.iterrows())
        return {"summary": f"Top {len(tab)} accident categories{where}, {self._period(y0, y1)}: {lines}. "
                           f"Total reports: {len(d):,}.",
                "table": tab, "chart": {"type": "bar", "x": "category", "y": "reports"}}

    def category_trend(self, category, year_from=None, year_to=None, mine_type=None):
        d, y0, y1 = self._filter(None, year_from, year_to, mine_type, category)
        s = d.groupby("year").size().reindex(range(y0, y1 + 1), fill_value=0)
        tab = s.rename("reports").reset_index()
        a, b = int(s.iloc[0]), int(s.iloc[-1])
        ch = f"{(b - a) / a * 100:+.0f}%" if a else "n/a"
        where = f" in {mine_type.lower()} mines" if mine_type else ""
        return {"summary": f"{nice(category)} reports{where} went from {a:,} in {y0} to {b:,} in {y1} ({ch}). "
                           f"Period: {self._period(y0, y1)}. Counts are reports, not injury rates.",
                "table": tab, "chart": {"type": "line", "x": "year", "y": "reports"}}

    def count_reports(self, category=None, year=None, year_from=None, year_to=None, mine_type=None, fatal_only=False):
        d, y0, y1 = self._filter(year, year_from, year_to, mine_type, category, fatal_only)
        what = (nice(category) + " ") if category else ""
        what += "fatal accident reports" if fatal_only else "reports"
        where = f" in {mine_type.lower()} mines" if mine_type else ""
        return {"summary": f"{len(d):,} {what}{where}, {self._period(y0, y1)}.",
                "table": pd.DataFrame({"period": [self._period(y0, y1)], "reports": [len(d)]}), "chart": None}

    def compare_mine_types(self, year=None, year_from=None, year_to=None, n=8):
        d, y0, y1 = self._filter(year, year_from, year_to)
        d = d[d.category != "UNKNOWN"]
        ct = pd.crosstab(d.category, d.mine_type, normalize="columns").mul(100).round(1)
        top = d.category.value_counts().index[:n]
        tab = ct.loc[top].reset_index()
        tot = d.mine_type.value_counts()
        diff = (ct.loc[top, "Coal"] - ct.loc[top, "Metal/Nonmetal"]).sort_values()
        return {"summary": f"Category shares by mine type, {self._period(y0, y1)} "
                           f"(coal {tot.get('Coal', 0):,} reports; metal/nonmetal {tot.get('Metal/Nonmetal', 0):,}). "
                           f"Most over-represented in coal: {nice(diff.index[-1])} ({diff.iloc[-1]:+.1f} pts); "
                           f"in metal/nonmetal: {nice(diff.index[0])} ({-diff.iloc[0]:+.1f} pts).",
                "table": tab, "chart": {"type": "bar_grouped", "x": "category", "y": ["Coal", "Metal/Nonmetal"]}}

    def fatalities_by_category(self, n=5, year=None, year_from=None, year_to=None, mine_type=None):
        d, y0, y1 = self._filter(year, year_from, year_to, mine_type, fatal_only=True)
        vc = d.category.value_counts()
        tab = pd.DataFrame({"category": vc.index[:n], "fatal_reports": vc.values[:n]})
        where = f" in {mine_type.lower()} mines" if mine_type else ""
        lines = "; ".join(f"{nice(r.category)} ({r.fatal_reports})" for _, r in tab.iterrows())
        return {"summary": f"{len(d):,} fatal accident reports{where}, {self._period(y0, y1)} "
                           f"(degree of injury = FATALITY). Leading categories: {lines}.",
                "table": tab, "chart": {"type": "bar", "x": "category", "y": "fatal_reports"}}

    # Dispatcher
    def run(self, call):
        fn, args = call["function"], dict(call.get("args", {}))
        if fn not in FUNCTIONS:
            raise ValueError(f"unknown function {fn}")
        if fn == "category_trend" and not args.get("category"):
            raise ValueError("category_trend needs a category")
        return getattr(self, fn)(**args)
