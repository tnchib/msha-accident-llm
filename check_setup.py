"""
Quick health check for the project (about 1 minute, CPU only).

    python check_setup.py

Checks Python + packages, data and model files, the analysis functions, the assistant's rule router
(40-question evaluation), the baseline classifier and similar-incident search, and reports whether a
CUDA GPU is visible for later training/inference. Prints PASS / WARN / FAIL with a fix for each problem.
"""
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
results = []


def check(name, fn, fix="", warn_only=False):
    t0 = time.time()
    try:
        msg = fn() or ""
        results.append(("PASS", name, msg))
        print(f"[PASS] {name} {msg} ({time.time() - t0:.1f}s)")
    except Exception as e:
        status = "WARN" if warn_only else "FAIL"
        results.append((status, name, f"{type(e).__name__}: {e}"))
        print(f"[{status}] {name}: {type(e).__name__}: {e}")
        if fix:
            print(f"       fix: {fix}")
        if not warn_only and "--verbose" in sys.argv:
            traceback.print_exc()


def py_version():
    v = sys.version_info
    assert (3, 10) <= (v.major, v.minor) <= (3, 13), f"Python {v.major}.{v.minor} (use 3.10-3.13)"
    return f"Python {v.major}.{v.minor}.{v.micro} at {sys.executable}"


def packages(names):
    def f():
        vers = []
        for n in names:
            m = importlib.import_module(n)
            vers.append(f"{n} {getattr(m, '__version__', '?')}")
        return ", ".join(vers)
    return f


def files():
    need = ["data/processed/train.csv", "data/processed/train_full.csv", "data/processed/val.csv",
            "data/processed/test.csv", "data/processed/labels.json", "data/processed/analytics.csv.gz",
            "results/tfidf_lr/model.joblib", "results/tfidf_lr/metrics.json"]
    missing = [p for p in need if not (ROOT / p).exists()]
    assert not missing, f"missing {missing}"
    return f"{len(need)} files present"


def analytics():
    from analytics import Analytics
    A = Analytics()
    s = A.top_categories(3, year=2025)["summary"]
    A.category_trend("MACHINERY", 2020, 2025); A.compare_mine_types(year_from=2020)
    A.fatalities_by_category(year_from=2015, year_to=2025); A.count_reports("ELECTRICAL", year=2024)
    return f"5 functions OK | e.g. {s[:80]}..."


def router_eval():
    from analytics import Analytics
    from router import RuleRouter
    import eval_router
    A = Analytics()
    qs = json.load(open(ROOT / "app" / "router_eval_questions.json"))["questions"]
    df = eval_router.evaluate(RuleRouter(A), qs, A)
    return f"rule router answer accuracy {df.answer_ok.mean():.0%} on {len(df)} questions (expected 90%)"


def classifier():
    from classifier import Classifier
    C = Classifier("tfidf_lr")
    a = C.predict("Employee was operating a haul truck when it backed into a berm and he was jarred, injuring his back.")
    b = C.predict("Employee felt a pop in his back.")
    assert a["label"] == "POWERED HAULAGE", a["label"]
    return (f"haul truck -> {a['label']} ({a['confidence']:.0%}, auto-coded={not a['deferred']}); "
            f"'pop in back' -> {b['label']} ({b['confidence']:.0%}, sent to review={b['deferred']})")


def similar():
    from classifier import SimilarIncidents
    S = SimilarIncidents()
    r = S.search("belt started and caught his hand in the tail pulley", 3)
    return f"{S.mode} search, top match: {r.iloc[0]['label']} (sim {r.iloc[0]['similarity']})"


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} sees no CUDA GPU (CPU-only build or no NVIDIA driver)")
    p = torch.cuda.get_device_properties(0)
    return f"{p.name}, {p.total_memory / 2**30:.1f} GB VRAM, torch {torch.__version__}"


print(f"Project folder: {ROOT}\n")
check("Python version", py_version, "install Python 3.11 or 3.12 from python.org")
check("Core packages", packages(["pandas", "numpy", "sklearn", "scipy", "joblib", "matplotlib"]),
      "pip install pandas numpy scikit-learn scipy joblib matplotlib tabulate")
check("App package", packages(["streamlit"]), "pip install streamlit")
check("Data and model files", files, "unzip the full msha-llm.zip into this folder")
check("Analysis functions (dashboard/assistant)", analytics)
check("Assistant router evaluation", router_eval)
check("Baseline classifier", classifier,
      "rebuild for your scikit-learn version: python src/baseline_tfidf.py --data data/processed "
      "--out results/tfidf_lr  &&  python src/evaluate.py --data data/processed --run results/tfidf_lr")
check("Similar-incident search", similar)
check("Training packages (optional, needed for GPT-2/Qwen)", packages(["torch", "transformers", "peft"]),
      "pip install torch transformers peft accelerate  (only needed for training / the LLM router)", warn_only=True)
check("GPU (optional)", gpu,
      "for local GPU use install the CUDA build: see https://pytorch.org/get-started/locally/", warn_only=True)

n_fail = sum(r[0] == "FAIL" for r in results)
print(f"\n{sum(r[0] == 'PASS' for r in results)} passed, {sum(r[0] == 'WARN' for r in results)} warnings, {n_fail} failed")
print("Ready: run the app with  streamlit run app/app.py" if n_fail == 0 else "Fix the FAIL items above, then rerun.")
sys.exit(1 if n_fail else 0)
