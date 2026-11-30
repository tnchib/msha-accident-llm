"""
Experiments E/F: prompt an instruction-tuned LLM with no training.

  E  zero-shot / static few-shot: categories only (+ optional fixed examples per class)
  F  retrieval-augmented prompting (RAG for classification): for each narrative, the k most similar
     historical reports (from results/retrieval/neighbors.npz, training years only) are inserted into the
     prompt together with their MSHA classification, most similar last (closest to the query).

The categories are listed as lettered options (A, B, C, ...). We read the model's next-token
probabilities for each option letter, which gives a full probability distribution over classes in
one forward pass (multiple-choice scoring, as in MMLU-style evaluation). Optional k-shot examples
are drawn from the training set.

    python src/zero_shot.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/zeroshot_qwen15
    python src/zero_shot.py --model Qwen/Qwen2.5-1.5B-Instruct --shots 1 --out results/oneshot_qwen15
    python src/zero_shot.py --model Qwen/Qwen2.5-1.5B-Instruct --rag results/retrieval/neighbors.npz --k_shots 5 --out results/rag5_qwen15

Because prompting is slow, val/test are random subsets (--n_val/--n_test); their row indices are
saved so compare.py can run paired tests on exactly the same narratives.
"""
import argparse
import json
import string
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def dtype_kw(dtype):
    """transformers >= 4.56 uses `dtype=`, older versions `torch_dtype=`."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def build_prompt(tok, classes, narrative, examples, retrieved=False):
    opts = "\n".join(f"{string.ascii_uppercase[i]}. {c.title()}" for i, c in enumerate(classes))
    sys = ("You are a mine safety analyst who codes accident reports for the US Mine Safety and Health "
           "Administration (MSHA). Classify each report by the circumstance that most directly contributed "
           "to the accident. Answer with the single letter of the correct category.")
    shots = ""
    if examples:
        head = "Similar past reports and how MSHA classified them:\n" if retrieved else "Examples:\n"
        shots = head + "\n".join(
            f"Report: {t}\nAnswer: {string.ascii_uppercase[classes.index(l)]}" for t, l in examples) + "\n\n"
    user = f"Categories:\n{opts}\n\n{shots}Report: {narrative}\nAnswer with one letter."
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{sys}\n\n{user}\nAnswer:"


@torch.no_grad()
def score(model, tok, prompts, letter_ids, bs, device):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(device)
        logits = model(**enc).logits[:, -1, :].float()           # left padding -> last position is real
        out.append(torch.log_softmax(logits[:, letter_ids], dim=-1).cpu())
        if (i // bs) % 20 == 0:
            print(f"  {i + len(prompts[i:i + bs])}/{len(prompts)}")
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", type=int, default=0, help="fixed examples per class from train.csv")
    ap.add_argument("--rag", default=None, help="neighbors.npz from retrieval.py -> retrieval-augmented prompts")
    ap.add_argument("--k_shots", type=int, default=5, help="retrieved examples per narrative (with --rag)")
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = json.load(open(data / "labels.json"))["classes"]
    assert len(classes) <= 26, "more than 26 classes: merge more rare classes"
    tr, va, te = (pd.read_csv(data / f) for f in ("train.csv", "val.csv", "test.csv"))
    rng = np.random.default_rng(a.seed)
    vi = np.sort(rng.choice(len(va), min(a.n_val, len(va)), replace=False))
    ti = np.sort(rng.choice(len(te), min(a.n_test, len(te)), replace=False))

    examples = []
    if a.shots:
        for c in classes:
            examples += [(t, c) for t in tr[tr.label == c].text.sample(a.shots, random_state=a.seed)]
        rng.shuffle(examples)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, **dtype_kw(dtype)).to(device).eval()

    letter_ids = []
    for L in string.ascii_uppercase[:len(classes)]:
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, f"letter {L} is not a single token"
        letter_ids.append(ids[0])

    if a.rag:
        nb = np.load(a.rag)
        hist = pd.read_csv(data / "train_full.csv")          # the same training-years index used by retrieval.py
        def mk(df, idx, ids, sims):
            prompts = []
            for i in idx:
                order = np.argsort(sims[i, :a.k_shots])     # ascending: most similar example placed last
                ex = [(hist.text.iloc[j], hist.label.iloc[j]) for j in ids[i, :a.k_shots][order]]
                prompts.append(build_prompt(tok, classes, df.text.iloc[i], ex, retrieved=True))
            return prompts
        pv, pt = mk(va, vi, nb["val_ids"], nb["val_sims"]), mk(te, ti, nb["test_ids"], nb["test_sims"])
    else:
        mk = lambda df, idx: [build_prompt(tok, classes, t, examples) for t in df.text.iloc[idx]]
        pv, pt = mk(va, vi), mk(te, ti)
    print(f"prompt length ~{len(tok(pt[0]).input_ids)} tokens; scoring {len(pv)} val + {len(pt)} test")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lv = score(model, tok, pv, letter_ids, a.batch_size, device)
    t0 = time.perf_counter()
    lt = score(model, tok, pt, letter_ids, a.batch_size, device)
    thr = len(pt) / (time.perf_counter() - t0)

    times = []
    for p in pt[:30]:
        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); score(model, tok, [p], letter_ids, 1, device)
        if device == "cuda": torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    np.savez_compressed(out / "outputs.npz", logits_val=lv, logits_test=lt,
                        y_val=va.label_id.values[vi], y_test=te.label_id.values[ti], val_idx=vi, test_idx=ti)
    json.dump({"model": a.model, "mode": (f"retrieval-augmented {a.k_shots}-shot prompting (no training)" if a.rag
                        else f"{a.shots}-shot prompting (no training)"), "trainable_params": 0,
               "total_params": sum(p.numel() for p in model.parameters()), "train_time_s": 0,
               "latency_ms_per_narrative_bs1": round(1000 * float(np.median(times[3:])), 1),
               "throughput_narratives_per_s": round(thr, 1),
               "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else 0,
               "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
               "n_test": int(len(ti)), "example_prompt": pt[0]},
              open(out / "meta.json", "w"), indent=2)
    print("done:", out)


if __name__ == "__main__":
    main()
