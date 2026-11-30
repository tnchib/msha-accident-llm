"""
Dense retrieval over historical MSHA narratives (the retrieval step of RAG).

1. Embed narratives with a sentence-embedding model (default thenlper/gte-small):
   mean-pooled last hidden states, L2-normalised, so inner product = cosine similarity.
2. Index only training-period narratives (train_full, 2011-2020), so no future reports leak into retrieval.
3. For each validation/test narrative, retrieve its k most similar historical reports.

Outputs (results/retrieval/):
  neighbors.npz          top-k training row indices + similarities for val and test (used by zero_shot.py --rag)
  retrieval_metrics.json label precision@k, hit@k, MRR of first same-class neighbour
  precision_at_k.png
and a kNN classifier run (results/embed_knn/) in the common format, evaluated by evaluate.py.
The app reuses the saved index (index_embeddings.npy) for the "similar incidents" feature.

    python src/retrieval.py --data data/processed --out results/retrieval
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


@torch.no_grad()
def embed(texts, model_name, batch_size=128, max_len=128, device=None, model=None, tok=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    order = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), batch_size):
        batch = [texts[j] for j in order[i:i + batch_size]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1)                       # mean pooling over real tokens
        out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype(np.float32))
        if (i // batch_size) % 100 == 0:
            print(f"  embedded {min(i + batch_size, len(texts))}/{len(texts)}")
    E = np.concatenate(out)
    res = np.empty_like(E); res[order] = E
    return res


def search(index_E, query_E, k):
    """Exact cosine search. Uses FAISS (IndexFlatIP) when installed, otherwise chunked numpy."""
    try:
        import faiss
        idx = faiss.IndexFlatIP(index_E.shape[1]); idx.add(index_E)
        sims, ids = idx.search(query_E, k)
        return ids, sims, "faiss.IndexFlatIP"
    except ImportError:
        ids, sims = [], []
        for i in range(0, len(query_E), 2048):
            S = query_E[i:i + 2048] @ index_E.T
            top = np.argpartition(-S, k, axis=1)[:, :k]
            ts = np.take_along_axis(S, top, 1)
            o = np.argsort(-ts, 1)
            ids.append(np.take_along_axis(top, o, 1)); sims.append(np.take_along_axis(ts, o, 1))
        return np.concatenate(ids), np.concatenate(sims), "numpy exact search"


def retrieval_metrics(nb_labels, y, ks=(1, 3, 5, 10, 20)):
    same = nb_labels == y[:, None]
    first = np.where(same.any(1), same.argmax(1) + 1, np.inf)
    m = {"mrr_first_same_class": float(np.mean(np.where(np.isfinite(first), 1 / first, 0)))}
    for k in ks:
        if k <= same.shape[1]:
            m[f"label_precision@{k}"] = float(same[:, :k].mean())
            m[f"hit@{k}"] = float(same[:, :k].any(1).mean())
    return m


def knn_logits(nb_labels, nb_sims, n_classes, k, temp=0.05):
    """Similarity-weighted vote of the k nearest historical reports -> class log-probabilities."""
    w = np.exp(nb_sims[:, :k] / temp)
    P = np.full((len(nb_labels), n_classes), 1e-3)
    for c in range(n_classes):
        P[:, c] += (w * (nb_labels[:, :k] == c)).sum(1)
    P /= P.sum(1, keepdims=True)
    return np.log(P)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/retrieval")
    ap.add_argument("--knn_out", default="results/embed_knn")
    ap.add_argument("--model", default="thenlper/gte-small")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--knn_k", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = json.load(open(data / "labels.json"))["classes"]
    idx_df, va, te = (pd.read_csv(data / f) for f in ("train_full.csv", "val.csv", "test.csv"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(a.model).to(device).eval()
    t0 = time.time()
    E_idx = embed(idx_df.text.tolist(), a.model, a.batch_size, model=model, tok=tok, device=device)
    E_va = embed(va.text.tolist(), a.model, a.batch_size, model=model, tok=tok, device=device)
    E_te = embed(te.text.tolist(), a.model, a.batch_size, model=model, tok=tok, device=device)
    embed_time = time.time() - t0
    np.save(out / "index_embeddings.npy", E_idx.astype(np.float16))

    t0 = time.time()
    ids_va, sims_va, engine = search(E_idx, E_va, a.k)
    ids_te, sims_te, _ = search(E_idx, E_te, a.k)
    search_ms = 1000 * (time.time() - t0) / (len(va) + len(te))
    np.savez_compressed(out / "neighbors.npz", val_ids=ids_va, val_sims=sims_va, test_ids=ids_te, test_sims=sims_te)

    y_idx = idx_df.label_id.values
    nl_va, nl_te = y_idx[ids_va], y_idx[ids_te]
    m = {"embedding_model": a.model, "index": "train_full (training years only)", "index_size": len(idx_df),
         "search_engine": engine, "embed_time_s": round(embed_time, 1), "search_ms_per_query": round(search_ms, 3),
         "val": retrieval_metrics(nl_va, va.label_id.values), "test": retrieval_metrics(nl_te, te.label_id.values)}
    json.dump(m, open(out / "retrieval_metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))

    ks = [k for k in (1, 3, 5, 10, 20) if k <= a.k]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(ks, [m["test"][f"label_precision@{k}"] for k in ks], "o-", label="label precision@k")
    ax.plot(ks, [m["test"][f"hit@{k}"] for k in ks], "s-", label="hit@k (≥1 same-class neighbour)")
    ax.set_xlabel("k retrieved reports"); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title("Retrieval quality on test narratives"); fig.tight_layout()
    fig.savefig(out / "precision_at_k.png", dpi=200); plt.close(fig)

    ko = Path(a.knn_out); ko.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ko / "outputs.npz",
                        logits_val=knn_logits(nl_va, sims_va, len(classes), a.knn_k),
                        logits_test=knn_logits(nl_te, sims_te, len(classes), a.knn_k),
                        y_val=va.label_id.values, y_test=te.label_id.values)
    n_params = sum(p.numel() for p in model.parameters())
    json.dump({"model": f"{a.model} embeddings + {a.knn_k}-NN vote", "mode": "retrieval only (no training)",
               "trainable_params": 0, "total_params": n_params, "train_time_s": round(embed_time, 1),
               "latency_ms_per_narrative_bs1": None, "peak_vram_mb": None,
               "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"},
              open(ko / "meta.json", "w"), indent=2)
    print(f"wrote {out}/ and {ko}/")


if __name__ == "__main__":
    main()
