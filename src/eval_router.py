"""
Evaluate the assistant's question router on app/router_eval_questions.json (40 questions, gold calls).

    python src/eval_router.py                                   # rule-based baseline only
    python src/eval_router.py --llm Qwen/Qwen2.5-1.5B-Instruct   # + LLM router (GPU recommended)

Metrics per router:
  function accuracy   right analysis function chosen
  call accuracy       right function AND arguments (after normalising equivalent forms)
  answer accuracy     the computed answer equals the gold call's answer (lenient: equivalent calls count)
  fallback rate       share of LLM outputs rejected by the validator (answered by rules instead)
  latency             seconds per question
Paired McNemar test (answer correctness) between routers. Output: results/router_eval/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from analytics import Analytics  # noqa: E402
from router import LLMRouter, RuleRouter  # noqa: E402

DEFAULT_N = {"top_categories": 5, "fatalities_by_category": 5, "compare_mine_types": 8}


def normalise(call, A):
    fn, a = call["function"], dict(call.get("args", {}))
    if "year" in a:
        y = a.pop("year"); a["year_from"], a["year_to"] = y, y
    if "year_from" in a or "year_to" in a:
        a.setdefault("year_from", A.first_year); a.setdefault("year_to", A.last_year)
        if a["year_from"] == A.first_year and a["year_to"] == A.last_year:
            a.pop("year_from"); a.pop("year_to")
    if fn in DEFAULT_N and a.get("n", DEFAULT_N[fn]) == DEFAULT_N[fn]:
        a.pop("n", None)
    if not a.get("fatal_only"):
        a.pop("fatal_only", None)
    return fn, tuple(sorted(a.items()))


def answer(call, A):
    try:
        return A.run({"function": call["function"], "args": call["args"]})["summary"]
    except Exception as e:
        return f"ERROR {e}"


def evaluate(router, qs, A):
    rows = []
    for item in qs:
        t0 = time.perf_counter()
        pred = router.route(item["question"])
        dt = time.perf_counter() - t0
        g = item["gold"]
        rows.append({"id": item["id"], "question": item["question"],
                     "gold": f"{g['function']}({g['args']})", "pred": f"{pred['function']}({pred['args']})",
                     "function_ok": pred["function"] == g["function"],
                     "call_ok": normalise(pred, A) == normalise(g, A),
                     "answer_ok": answer(pred, A) == answer(g, A),
                     "fallback": "rejected" in str(pred.get("router", "")),
                     "latency_s": dt, "raw": pred.get("raw", "")})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "app" / "router_eval_questions.json"))
    ap.add_argument("--llm", default=None, help="e.g. Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="results/router_eval")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    A = Analytics()
    qs = json.load(open(a.questions))["questions"]

    routers = [RuleRouter(A)]
    if a.llm:
        routers.append(LLMRouter(A, a.llm))
    res, summary = {}, []
    for r in routers:
        name = "rules" if isinstance(r, RuleRouter) else f"llm:{a.llm.split('/')[-1]}"
        df = evaluate(r, qs, A)
        df.to_csv(out / f"{name.replace(':', '_')}_predictions.csv", index=False)
        res[name] = df
        summary.append({"router": name, "n": len(df), "function_accuracy": df.function_ok.mean(),
                        "call_accuracy": df.call_ok.mean(), "answer_accuracy": df.answer_ok.mean(),
                        "fallback_rate": df.fallback.mean(), "mean_latency_s": df.latency_s.mean()})
    s = pd.DataFrame(summary)
    print(s.round(3).to_string(index=False))
    if len(res) == 2:
        (n1, d1), (n2, d2) = res.items()
        fixes = int((~d1.answer_ok & d2.answer_ok).sum()); breaks = int((d1.answer_ok & ~d2.answer_ok).sum())
        p = binomtest(fixes, fixes + breaks, 0.5).pvalue if fixes + breaks else 1.0
        print(f"\nMcNemar ({n2} vs {n1}, answer correctness): fixes {fixes}, breaks {breaks}, p = {p:.4f}")
        s.attrs["mcnemar"] = {"fixes": fixes, "breaks": breaks, "p": p}
    json.dump({"summary": s.to_dict("records"), **({"mcnemar": s.attrs["mcnemar"]} if s.attrs else {})},
              open(out / "router_eval.json", "w"), indent=2, default=float)
    for name, df in res.items():
        bad = df[~df.answer_ok]
        if len(bad):
            print(f"\n{name} wrong answers:")
            print(bad[["id", "question", "gold", "pred"]].to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    main()
