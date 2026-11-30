"""
Classification backends + similar-incident search for the app.

Backends (auto-detected in results/, best first):
  qwen05_lora      Qwen2.5-0.5B + LoRA adapter          (results/qwen05_lora/model)
  gpt2_last_block  GPT-2 small, trained top layers      (results/gpt2_last_block/model)
  tfidf_lr         TF-IDF + logistic regression          (results/tfidf_lr/model.joblib)

Calibration (temperature) and the human-review threshold come from that run's metrics.json, i.e.
they were fitted on the validation set by evaluate.py, not tuned by hand.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DATA = ROOT / "results", ROOT / "data" / "processed"
PREFERENCE = ["qwen05_lora", "gpt2_last_block", "gpt2_head", "tfidf_lr"]


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def llm_stack_available():
    """True when PyTorch and transformers are installed (needed for the GPT-2/Qwen models and the LLM router).
    The hosted demo and a plain `pip install -r requirements.txt` do not install them."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def available_backends():
    out = []
    llm_ok = llm_stack_available()
    for name in PREFERENCE:
        d = RESULTS / name
        if (d / "model.joblib").exists():
            out.append(name)
        elif llm_ok and ((d / "model" / "adapter_config.json").exists()
                         or (d / "model" / "trainable_weights.pt").exists()):
            out.append(name)
    return out


class Classifier:
    def __init__(self, run_name):
        self.run = run_name
        d = RESULTS / run_name
        self.classes = json.load(open(DATA / "labels.json"))["classes"]
        m = json.load(open(d / "metrics.json")) if (d / "metrics.json").exists() else {}
        self.metrics = m
        self.T = m.get("temperature", 1.0)
        self.threshold, self.target = None, None
        for t in (0.95, 0.90):
            d_ = next((x for x in m.get("deferral", []) if x["target_accuracy"] == t and x.get("threshold")), None)
            if d_:
                self.threshold, self.target = d_["threshold"], t
                self.auto_share = d_.get("test_coverage_auto")
                break
        if (d / "model.joblib").exists():
            import joblib
            self.kind, self.m = "tfidf", joblib.load(d / "model.joblib")
        else:
            self._load_transformer(d)

    def _load_transformer(self, d):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        meta = json.load(open(d / "meta.json"))
        self.tok = AutoTokenizer.from_pretrained(d / "model")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(num_labels=len(self.classes))
        if (d / "model" / "adapter_config.json").exists():
            from peft import PeftConfig, PeftModel
            base_name = PeftConfig.from_pretrained(d / "model").base_model_name_or_path
            base = AutoModelForSequenceClassification.from_pretrained(base_name, **kw)
            base.config.pad_token_id = self.tok.pad_token_id
            self.model = PeftModel.from_pretrained(base, d / "model")
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(meta["model"], **kw)
            self.model.config.pad_token_id = self.tok.pad_token_id
            self.model.load_state_dict(torch.load(d / "model" / "trainable_weights.pt", map_location="cpu"), strict=False)
        if self.device == "cuda":
            self.model.half()
        self.model.to(self.device).eval()
        self.kind = "transformer"

    def logits(self, text):
        if self.kind == "tfidf":
            from scipy.sparse import hstack
            X = hstack([self.m["word"].transform([text]), self.m["char"].transform([text])]).tocsr()
            p = np.zeros(len(self.classes)); p[self.m["clf"].classes_] = self.m["clf"].predict_proba(X)[0]
            return np.log(np.clip(p, 1e-12, 1))
        torch = self.torch
        enc = self.tok(text, truncation=True, max_length=128, return_tensors="pt").to(self.device)
        with torch.no_grad():
            return self.model(**enc).logits[0].float().cpu().numpy()

    def predict(self, text):
        p = softmax(self.logits(text) / self.T)
        top = np.argsort(-p)[:3]
        conf = float(p[top[0]])
        return {"label": self.classes[top[0]], "confidence": conf,
                "top3": [(self.classes[i], float(p[i])) for i in top],
                "deferred": self.threshold is not None and conf < self.threshold,
                "threshold": self.threshold, "target_accuracy": self.target}


class SimilarIncidents:
    """Dense retrieval over training-period reports (gte-small index from retrieval.py);
    falls back to TF-IDF cosine similarity if the index or embedding model is unavailable."""

    def __init__(self):
        self.hist = pd.read_csv(DATA / "train_full.csv")
        idx = RESULTS / "retrieval" / "index_embeddings.npy"
        self.mode = "tfidf"
        if idx.exists():
            try:
                import sys
                sys.path.insert(0, str(ROOT / "src"))
                import torch
                from retrieval import embed
                from transformers import AutoModel, AutoTokenizer
                name = json.load(open(RESULTS / "retrieval" / "retrieval_metrics.json"))["embedding_model"]
                self.E = np.load(idx).astype(np.float32)
                assert len(self.E) == len(self.hist), "index/train_full mismatch: rerun retrieval.py"
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.tok = AutoTokenizer.from_pretrained(name)
                self.emb = AutoModel.from_pretrained(name).to(self.device).eval()
                self._embed = lambda t: embed([t], name, model=self.emb, tok=self.tok, device=self.device)[0]
                self.mode = f"dense ({name})"
            except Exception as e:
                print("dense retrieval unavailable, using TF-IDF:", e)
        if self.mode == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            self.X = self.vec.fit_transform(self.hist.text)

    def search(self, text, k=3):
        if self.mode == "tfidf":
            sims = (self.X @ self.vec.transform([text]).T).toarray().ravel()
        else:
            sims = self.E @ self._embed(text)
        top = np.argsort(-sims)[:k]
        cols = [c for c in ("year", "label", "text", "DOCUMENT_NO") if c in self.hist.columns]
        r = self.hist.iloc[top][cols].copy()
        r.insert(0, "similarity", sims[top].round(3))
        return r
