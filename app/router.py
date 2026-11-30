"""
Question -> approved analysis function call.

RuleRouter : regex/keyword baseline (deterministic, no model).
LLMRouter  : instruction-tuned LLM (default Qwen2.5-1.5B-Instruct) reads the question and returns JSON
             {"function": ..., "args": {...}} choosing from the approved functions only (function calling /
             query routing). Output is validated; anything invalid falls back to RuleRouter.
             The LLM never computes or states statistics - pandas does (analytics.py).
"""
import json
import re

from analytics import ALLOWED_ARGS, ARG_TYPES, FUNCTIONS

WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _years(q, last_year):
    q = q.lower()
    ys = [int(y) for y in re.findall(r"\b(20[0-3]\d|19\d\d)\b", q)]
    m = re.search(r"(?:last|past)\s+(\d+|" + "|".join(WORD_NUM) + r")\s+years", q)
    if m:
        k = int(m.group(1)) if m.group(1).isdigit() else WORD_NUM[m.group(1)]
        return {"year_from": last_year - k + 1, "year_to": last_year}
    if re.search(r"\bsince\b", q) and ys:
        return {"year_from": ys[0], "year_to": last_year}
    if len(ys) >= 2:
        return {"year_from": min(ys), "year_to": max(ys)}
    if len(ys) == 1:
        return {"year": ys[0]}
    if "this year" in q or "so far" in q:
        return {"year": last_year}
    if "last year" in q:
        return {"year": last_year - 1}
    return {}


def _n(q):
    m = re.search(r"\btop\s+(\d+|" + "|".join(WORD_NUM) + r")\b", q.lower())
    if m:
        return int(m.group(1)) if m.group(1).isdigit() else WORD_NUM[m.group(1)]
    return None


class RuleRouter:
    name = "rules"

    def __init__(self, analytics):
        self.A = analytics

    def route(self, q):
        low = q.lower()
        args = _years(q, self.A.last_year)
        n = _n(q)
        cat = self.A.find_category_in_question(q)
        has_coal, has_metal = "coal" in low, bool(re.search(r"metal|non-?metal|m/nm", low))
        mine = None if (has_coal and has_metal) else ("Coal" if has_coal else "Metal/Nonmetal" if has_metal else None)
        fatal = bool(re.search(r"fatal|death|deaths|died|killed|deadly", low))
        trend = bool(re.search(r"trend|chang|over time|increas|decreas|per year|each year|by year|over the years|better|worse|improv|declin|ris(e|ing)", low))
        count = bool(re.search(r"how many|number of|count|total", low))

        if has_coal and has_metal or re.search(r"\bcompare|comparison|versus|\bvs\b", low) and not cat:
            fn, a = "compare_mine_types", {k: v for k, v in args.items()}
            if n: a["n"] = n
        elif fatal and not count and not trend:
            fn, a = "fatalities_by_category", dict(args)
            if n: a["n"] = n
            if mine: a["mine_type"] = mine
        elif trend and cat:
            fn = "category_trend"
            a = {"category": cat}
            if "year" in args:
                a.update(year_from=args["year"], year_to=self.A.last_year)
            else:
                a.update({k: v for k, v in args.items() if k in ("year_from", "year_to")})
            if mine: a["mine_type"] = mine
        elif count:
            fn, a = "count_reports", dict(args)
            if cat: a["category"] = cat
            if mine: a["mine_type"] = mine
            if fatal: a["fatal_only"] = True
        else:
            fn, a = "top_categories", dict(args)
            if n: a["n"] = n
            if mine: a["mine_type"] = mine
        return {"function": fn, "args": a, "router": self.name}


SYSTEM = """You translate questions about US mine accident reports (MSHA data, {y0}-{y1}) into ONE function call.
Functions:
{funcs}
Valid categories: {cats}
mine_type is "Coal" or "Metal/Nonmetal". Use year for a single year, year_from/year_to for ranges.
"Last N years" means year_from={y1}-N+1, year_to={y1}. Omit arguments the question does not mention.
Reply with JSON only: {{"function": "...", "args": {{...}}}}"""

EXAMPLES = [
    ("What were the top 3 accident categories in 2025?", {"function": "top_categories", "args": {"n": 3, "year": 2025}}),
    ("How have hoisting accidents changed between 2015 and 2024?",
     {"function": "category_trend", "args": {"category": "HOISTING", "year_from": 2015, "year_to": 2024}}),
    ("How many fatal accidents were there in coal mines in 2022?",
     {"function": "count_reports", "args": {"year": 2022, "mine_type": "Coal", "fatal_only": True}}),
    ("Compare coal and metal/nonmetal mines since 2018",
     {"function": "compare_mine_types", "args": {"year_from": 2018, "year_to": "{y1}"}}),
    ("Which categories caused the most deaths?", {"function": "fatalities_by_category", "args": {}}),
]


class LLMRouter:
    name = "llm"

    def __init__(self, analytics, model_name="Qwen/Qwen2.5-1.5B-Instruct", device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.A, self.torch = analytics, torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device).eval()
        self.model_name = model_name
        self.fallback = RuleRouter(analytics)
        y0, y1 = analytics.first_year, analytics.last_year
        self.system = SYSTEM.format(y0=y0, y1=y1, funcs="\n".join(f"- {k}: {v}" for k, v in FUNCTIONS.items()),
                                    cats="; ".join(analytics.categories))
        self.examples = [(q, json.loads(json.dumps(c).replace('"{y1}"', str(y1)))) for q, c in EXAMPLES]

    def _prompt(self, q):
        msgs = [{"role": "system", "content": self.system}]
        for eq, ec in self.examples:
            msgs += [{"role": "user", "content": eq}, {"role": "assistant", "content": json.dumps(ec)}]
        msgs.append({"role": "user", "content": q})
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return "\n".join(m["content"] for m in msgs) + "\n"

    def validate(self, call):
        fn = call.get("function")
        if fn not in FUNCTIONS:
            raise ValueError(f"unknown function {fn!r}")
        clean = {}
        for k, v in (call.get("args") or {}).items():
            if k not in ALLOWED_ARGS[fn] or v in (None, "", []):
                continue
            if k == "category":
                v = self.A.resolve_category(v)
                if v is None:
                    raise ValueError("unknown category")
            elif k == "mine_type":
                v = self.A.resolve_mine_type(v)
                if v is None:
                    continue
            elif ARG_TYPES[k] is bool:
                v = v if isinstance(v, bool) else str(v).lower() == "true"
            else:
                v = ARG_TYPES[k](v)
            clean[k] = v
        if fn == "category_trend" and "category" not in clean:
            raise ValueError("category_trend without category")
        return {"function": fn, "args": clean}

    def route(self, q):
        torch = self.torch
        enc = self.tok(self._prompt(q), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=96, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        text = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            m = re.search(r"\{.*\}", text, re.S)
            call = self.validate(json.loads(m.group(0)))
            call.update(router=self.name, raw=text.strip())
            return call
        except Exception as e:                                   # invalid / hallucinated call -> safe fallback
            call = self.fallback.route(q)
            call.update(router=f"rules (LLM output rejected: {type(e).__name__})", raw=text.strip())
            return call
