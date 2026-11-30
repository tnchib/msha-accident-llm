"""
Mining Safety AI: incident classification, human review and historical accident analysis.

    streamlit run app/app.py

Tab 1  Classify a report : fine-tuned model (or baseline) + calibrated confidence; low-confidence reports
                           are routed to a human reviewer; similar historical incidents; review log.
Tab 2  Dashboard         : report counts by category and over time (counts, not rates).
Tab 3  Ask the data      : questions -> approved analysis function (rules or LLM router) -> pandas answer.
"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from analytics import FUNCTIONS, Analytics, nice  # noqa: E402
from classifier import Classifier, SimilarIncidents, available_backends, llm_stack_available  # noqa: E402
from router import LLMRouter, RuleRouter  # noqa: E402

REVIEW_LOG = ROOT / "data" / "review_log.csv"
EXAMPLES = [
    "Employee was operating a haul truck when it backed into a berm and he was jarred, injuring his lower back.",
    "While changing a conveyor idler the belt started and caught his hand between the belt and the tail pulley.",
    "Miner was installing roof bolts when a piece of rock fell from the roof striking his shoulder.",
    "Employee felt a pop in his back.",
]
QUESTIONS = [
    "What were the top 3 accident categories in 2025?",
    "How have machinery incidents changed from 2020 to 2025?",
    "Compare accidents in coal and metal/nonmetal mining since 2020",
    "How many electrical incidents were recorded in 2024?",
    "Which categories had the most reported fatalities over the last 10 years?",
]

st.set_page_config(page_title="Mining Safety AI", layout="wide")


@st.cache_resource
def get_analytics():
    return Analytics()


@st.cache_resource
def get_classifier(name):
    return Classifier(name)


@st.cache_resource
def get_similar():
    return SimilarIncidents()


@st.cache_resource
def get_llm_router(model_name):
    return LLMRouter(get_analytics(), model_name)


A = get_analytics()

# Sidebar
with st.sidebar:
    st.header("Mining Safety AI")
    st.caption("Research prototype. US MSHA accident reports, "
               f"{A.first_year}–{A.last_year} (data to {A.meta['latest_accident_date']}).")
    backends = available_backends()
    if not backends:
        st.error("No trained model found in results/. Run src/baseline_tfidf.py first.")
        st.stop()
    backend = st.selectbox("Classifier", backends, help="Best available model is listed first.")
    if llm_stack_available():
        router_choice = st.radio("Assistant router", ["Rules (keyword baseline)", "LLM (Qwen2.5-Instruct)"])
        llm_name = st.text_input("Router model", "Qwen/Qwen2.5-1.5B-Instruct",
                                 disabled=router_choice.startswith("Rules"))
    else:
        router_choice, llm_name = "Rules (keyword baseline)", None
        st.caption("Running the TF-IDF baseline and the rule-based assistant. The fine-tuned Qwen + LoRA "
                   "model and the LLM router need PyTorch; see the README to run them locally.")
    st.divider()
    st.caption("Decision support only. Classifications are suggestions for a qualified safety analyst; "
               "counts are reports to MSHA, not injury rates.")

tab1, tab2, tab3 = st.tabs(["Classify a report", "Dashboard", "Ask the data"])

# Tab 1: classify a report
with tab1:
    clf = get_classifier(backend)
    st.subheader("Classify an accident narrative")
    c1, c2 = st.columns([3, 2])
    with c1:
        ex = st.selectbox("Example narratives", ["(type your own)"] + EXAMPLES)
        text = st.text_area("Accident narrative", "" if ex == "(type your own)" else ex, height=120,
                            placeholder="Describe what happened, as written on MSHA Form 7000-1")
        go = st.button("Classify", type="primary", disabled=not text.strip())
    with c2:
        st.markdown(f"**Model:** `{backend}`")
        if clf.threshold:
            st.markdown(f"**Human-review rule:** reports with calibrated confidence below "
                        f"**{clf.threshold:.2f}** go to an analyst (threshold fitted on validation data to "
                        f"target {clf.target:.0%} accuracy on auto-coded reports).")
        if clf.metrics:
            st.markdown(f"**Test macro-F1:** {clf.metrics['test_macro_f1']:.3f}  ·  "
                        f"**accuracy:** {clf.metrics['test_accuracy']:.3f}")

    if go:
        st.session_state["last"] = {"text": text, "pred": clf.predict(text)}

    if "last" in st.session_state:
        text, r = st.session_state["last"]["text"], st.session_state["last"]["pred"]
        st.divider()
        a, b = st.columns([2, 3])
        with a:
            if r["deferred"]:
                st.warning(f"Sent to a safety analyst for review: confidence {r['confidence']:.0%} "
                           f"is below the review threshold.")
            else:
                st.success(f"Auto-coded: **{nice(r['label'])}** ({r['confidence']:.0%} confidence)")
            st.markdown("**Top 3 categories (calibrated probability)**")
            st.bar_chart(pd.DataFrame({"category": [nice(c) for c, _ in r["top3"]],
                                       "probability": [p for _, p in r["top3"]]}).set_index("category"),
                         horizontal=True, height=180)
        with b:
            sim = get_similar()
            st.markdown(f"**Similar historical reports (2011–2020)** · retrieval: {sim.mode}")
            st.dataframe(sim.search(text, 3), hide_index=True, width="stretch")

        st.markdown("**Reviewer decision**")
        with st.form("review"):
            cats = clf.classes
            final = st.selectbox("Final classification", cats, index=cats.index(r["label"]),
                                 format_func=nice)
            reviewer = st.text_input("Reviewer", "safety_analyst_1")
            note = st.text_input("Note (optional)")
            if st.form_submit_button("Record decision"):
                row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model": backend,
                       "narrative": text, "predicted": r["label"], "confidence": round(r["confidence"], 4),
                       "routed_to_review": r["deferred"], "final": final,
                       "action": "confirmed" if final == r["label"] else "corrected",
                       "reviewer": reviewer, "note": note}
                pd.DataFrame([row]).to_csv(REVIEW_LOG, mode="a", header=not REVIEW_LOG.exists(), index=False)
                st.success(f"Recorded: {row['action']} as {nice(final)}")

    if REVIEW_LOG.exists():
        log = pd.read_csv(REVIEW_LOG)
        with st.expander(f"Review log ({len(log)} decisions, {(log.action == 'corrected').mean():.0%} corrected)"):
            st.dataframe(log.tail(20), hide_index=True, width="stretch")
            st.download_button("Download review log (CSV)", log.to_csv(index=False), "review_log.csv")

# Tab 2: dashboard
with tab2:
    st.subheader("Historical accident reports")
    f1, f2 = st.columns([3, 1])
    y0, y1 = f1.slider("Years", A.first_year, A.last_year, (2015, A.last_year))
    mt = f2.selectbox("Mine type", ["All", "Coal", "Metal/Nonmetal"])
    mine = None if mt == "All" else mt
    d, _, _ = A._filter(year_from=y0, year_to=y1, mine_type=mine)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Reports", f"{len(d):,}")
    k2.metric("Fatal reports", f"{int(d.fatal.sum()):,}")
    k3.metric("Most common category", nice(d[d.category != "UNKNOWN"].category.mode().iat[0]) if len(d) else "–")
    k4.metric("Leading fatal category", nice(d[d.fatal].category.mode().iat[0]) if d.fatal.any() else "–")
    if y1 >= A.last_year:
        st.caption(f"{A.last_year} is a partial year (data to {A.meta['latest_accident_date']}).")

    g1, g2 = st.columns(2)
    with g1:
        top = A.top_categories(8, year_from=y0, year_to=y1, mine_type=mine)["table"]
        top["category"] = top.category.map(nice)
        st.markdown("**Top accident categories**")
        st.bar_chart(top.set_index("category")["reports"], horizontal=True, height=320)
    with g2:
        default = [c for c in ["POWERED HAULAGE", "MACHINERY", "SLIP OR FALL OF PERSON"] if c in A.categories]
        pick = st.multiselect("Trend for categories", A.categories, default=default, format_func=nice)
        trend = pd.DataFrame({nice(c): A.category_trend(c, y0, y1, mine)["table"].set_index("year")["reports"]
                              for c in pick})
        st.markdown("**Reports per year**")
        if len(trend.columns):
            st.line_chart(trend, height=280)
    st.caption("Report counts depend on how many people worked in mining each year; a fall in reports is not "
               "by itself evidence of improved safety. Injury rates would need MSHA hours-worked data.")

# Tab 3: ask the data
with tab3:
    st.subheader("Ask the data")
    st.caption("Questions are mapped to one of five approved analysis functions; every number comes from "
               "pandas over the MSHA records, never from the language model. Functions: "
               + ", ".join(f"`{f}`" for f in FUNCTIONS))
    if router_choice.startswith("LLM"):
        try:
            router = get_llm_router(llm_name)
        except Exception as e:
            st.error(f"Could not load {llm_name} ({e}); using the rule router.")
            router = RuleRouter(A)
    else:
        router = RuleRouter(A)

    cols = st.columns(len(QUESTIONS))
    clicked = next((q for c, q in zip(cols, QUESTIONS) if c.button(q, width="stretch")), None)
    q = st.chat_input("e.g. How many fatal accidents were there in coal mines in 2023?") or clicked
    st.session_state.setdefault("chat", [])
    if q:
        call = router.route(q)
        try:
            res = A.run(call)
            st.session_state.chat.append({"q": q, "call": call, "res": res})
        except Exception as e:
            st.session_state.chat.append({"q": q, "call": call, "res": {"summary": f"Could not answer: {e}",
                                                                        "table": None, "chart": None}})
    for turn in reversed(st.session_state.chat[-6:]):
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            res, call = turn["res"], turn["call"]
            st.write(res["summary"])
            args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
            st.caption(f"Interpreted as `{call['function']}({args})` · router: {call.get('router')}")
            if res.get("table") is not None:
                t = res["table"].copy()
                if "category" in t:
                    t["category"] = t.category.map(nice)
                ch = res.get("chart")
                if ch and ch["type"] == "bar":
                    st.bar_chart(t.set_index(ch["x"])[ch["y"]], horizontal=True, height=260)
                elif ch and ch["type"] == "line":
                    st.line_chart(t.set_index(ch["x"])[ch["y"]], height=240)
                elif ch and ch["type"] == "bar_grouped":
                    st.bar_chart(t.set_index(ch["x"])[ch["y"]], horizontal=True, stack=False, height=320)
                with st.expander("Data"):
                    st.dataframe(t, hide_index=True)
