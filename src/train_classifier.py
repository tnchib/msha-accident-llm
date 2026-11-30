"""
Experiments B-D: fine-tune a pretrained decoder LLM as a narrative classifier.

The model reads the narrative; the hidden state of the last token feeds a linear
classification head (same idea as Raschka, 2024, ch. 6, where the last token's
output is used because causal attention lets it see the whole sequence).

  B  GPT-2 small, head only (frozen backbone):
       python src/train_classifier.py --model gpt2 --mode head --out results/gpt2_head
  C  GPT-2 small, last block + final LayerNorm + head (the setting in Raschka, 2024, ch. 6):
       python src/train_classifier.py --model gpt2 --mode last_block --out results/gpt2_last_block
  D  Qwen2.5-0.5B with LoRA adapters on all linear layers + trainable head:
       python src/train_classifier.py --model Qwen/Qwen2.5-0.5B --mode lora --out results/qwen05_lora
     (optional) full fine-tune for comparison:  --mode full

Writes results/<run>/{outputs.npz, meta.json, history.json, loss_curves.png} and the trained
weights (LoRA adapter or trainable layers) in results/<run>/model/.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DEFAULT_LR = {"head": 1e-3, "last_block": 5e-5, "full": 2e-5, "lora": 2e-4}


def dtype_kw(dtype):
    """transformers >= 4.56 uses `dtype=`, older versions `torch_dtype=`."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def blocks_and_norm(model):
    base = model.base_model
    blocks = next(getattr(base, a) for a in ("h", "layers") if hasattr(base, a))
    norm = next(getattr(base, a) for a in ("ln_f", "norm") if hasattr(base, a))
    return blocks, norm


def configure_trainable(model, mode, args):
    if mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        if model.config.model_type == "gpt2":
            targets, fan = ["c_attn", "c_proj", "c_fc"], True
        else:
            targets, fan = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], False
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha,
                         lora_dropout=0.05, target_modules=targets, fan_in_fan_out=fan)
        return get_peft_model(model, cfg)          # PEFT keeps the classification head ("score") trainable
    for p in model.parameters():
        p.requires_grad = mode == "full"
    if mode in ("head", "last_block"):
        for p in model.score.parameters():
            p.requires_grad = True
    if mode == "last_block":
        blocks, norm = blocks_and_norm(model)
        for p in list(blocks[-1].parameters()) + list(norm.parameters()):
            p.requires_grad = True
    return model


class Narratives(torch.utils.data.Dataset):
    def __init__(self, df, tok, max_len):
        self.ids = tok(df.text.astype(str).tolist(), truncation=True, max_length=max_len,
                       add_special_tokens=True)["input_ids"]
        self.y = df.label_id.values.astype(int)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.ids[i], self.y[i]


def make_collate(pad_id):
    def collate(batch):
        L = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, _) in enumerate(batch):            # right padding; model picks the last non-pad token
            ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
        return ids, att, torch.tensor([y for _, y in batch])
    return collate


@torch.no_grad()
def predict(model, ds, bs, device, amp_dtype, collate):
    model.eval()
    order = np.argsort([len(x) for x in ds.ids])                 # length-sorted batches = less padding
    sub = torch.utils.data.Subset(ds, order)
    out, losses = [], []
    for ids, att, y in DataLoader(sub, batch_size=bs, collate_fn=collate):
        ids, att, y = ids.to(device), att.to(device), y.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(input_ids=ids, attention_mask=att).logits.float()
        losses.append(torch.nn.functional.cross_entropy(logits, y, reduction="sum").item())
        out.append(logits.cpu())
    logits = torch.cat(out).numpy()
    res = np.empty_like(logits); res[order] = logits                # restore original order
    return res, sum(losses) / len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--mode", choices=["head", "last_block", "full", "lora"], default="last_block")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--class_weight", choices=["none", "sqrt", "balanced"], default="sqrt")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--evals_per_epoch", type=int, default=2)
    ap.add_argument("--gradient_checkpointing", action="store_true", help="saves VRAM (e.g. 4 GB laptop GPU)")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--max_train", type=int, default=None, help="subsample training set (quick runs)")
    ap.add_argument("--max_eval", type=int, default=None, help="subsample val/test (smoke tests only)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    lr = args.lr or DEFAULT_LR[args.mode]

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = json.load(open(data / "labels.json"))
    classes = labels["classes"]
    tr, va, te = (pd.read_csv(data / f) for f in ("train.csv", "val.csv", "test.csv"))
    if args.max_train:
        tr = tr.sample(min(args.max_train, len(tr)), random_state=args.seed)
    if args.max_eval:
        va, te = va.head(args.max_eval), te.head(args.max_eval)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = None
    if device == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"device={device} amp={amp_dtype} model={args.model} mode={args.mode} lr={lr}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={c: i for i, c in enumerate(classes)}, **dtype_kw(torch.float32))
    model.config.pad_token_id = tok.pad_token_id
    model = configure_trainable(model, args.mode, args)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.2f}%)")

    collate = make_collate(tok.pad_token_id)
    ds_tr, ds_va, ds_te = (Narratives(d, tok, args.max_len) for d in (tr, va, te))
    dl = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    counts = np.bincount(ds_tr.y, minlength=len(classes)).astype(float)
    if args.class_weight == "none":
        w = np.ones(len(classes))
    else:
        w = (counts.sum() / (len(classes) * np.maximum(counts, 1))) ** (0.5 if args.class_weight == "sqrt" else 1.0)
        w = w / w.mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(dl) // args.grad_accum)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    eval_points = set(np.linspace(0, len(dl), args.evals_per_epoch + 1, dtype=int)[1:])
    print(f"{len(ds_tr):,} training narratives, {steps_per_epoch} optimiser steps/epoch, {args.epochs} epochs")

    history, best_f1, step, run_loss, run_n, n_bad = [], -1.0, 0, 0.0, 0, 0
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        for it, (ids, att, y) in enumerate(dl, start=1):
            ids, att, y = ids.to(device), att.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = loss_fn(logits.float(), y) / args.grad_accum
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                run_loss += loss.item() * args.grad_accum; run_n += 1
            else:                                            # fp16 overflow guard (T4/P100 have no bf16)
                n_bad += 1
                if n_bad > 50:
                    raise RuntimeError("Loss was NaN/inf on >50 batches (fp16 overflow). Rerun with --no_amp "
                                       "(fp32, slower) or a lower --lr.")
            if it % args.grad_accum == 0 or it == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
            if it in eval_points:
                lv, vloss = predict(model, ds_va, args.eval_batch_size, device, amp_dtype, collate)
                vf1 = f1_score(ds_va.y, lv.argmax(1), average="macro", zero_division=0)
                history.append({"epoch": epoch + it / len(dl), "step": step, "train_loss": run_loss / max(run_n, 1),
                                "val_loss": vloss, "val_macro_f1": vf1, "elapsed_s": time.time() - t_start})
                print(f"epoch {epoch + it / len(dl):.2f} | train loss {run_loss / max(run_n, 1):.4f} | "
                      f"val loss {vloss:.4f} | val macro-F1 {vf1:.4f} | {time.time() - t_start:.0f}s")
                run_loss, run_n = 0.0, 0
                if vf1 > best_f1:
                    best_f1 = vf1
                    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_names}
                    torch.save(sd, out / "best_trainable.pt")
                model.train()
    train_time = time.time() - t_start
    peak_train = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0

    model.load_state_dict(torch.load(out / "best_trainable.pt"), strict=False)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lv, _ = predict(model, ds_va, args.eval_batch_size, device, amp_dtype, collate)
    t0 = time.perf_counter()
    lt, _ = predict(model, ds_te, args.eval_batch_size, device, amp_dtype, collate)
    if device == "cuda":
        torch.cuda.synchronize()
    thr = len(ds_te) / (time.perf_counter() - t0)
    peak_inf = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0

    one = torch.utils.data.Subset(ds_te, range(min(100, len(ds_te))))
    model.eval()
    with torch.no_grad():
        times = []
        for ids, att, _ in DataLoader(one, batch_size=1, collate_fn=collate):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                model(input_ids=ids.to(device), attention_mask=att.to(device))
            if device == "cuda": torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    lat = 1000 * float(np.median(times[5:] if len(times) > 10 else times))

    np.savez_compressed(out / "outputs.npz", logits_val=lv, logits_test=lt, y_val=ds_va.y, y_test=ds_te.y)
    meta = {"model": args.model, "mode": args.mode, "lr": lr, "epochs": args.epochs, "batch_size": args.batch_size,
            "max_len": args.max_len, "class_weight": args.class_weight, "lora_r": args.lora_r if args.mode == "lora" else None,
            "n_train": len(ds_tr), "trainable_params": n_train, "total_params": n_total,
            "best_val_macro_f1": best_f1, "nonfinite_loss_batches": n_bad, "train_time_s": round(train_time, 1),
            "latency_ms_per_narrative_bs1": round(lat, 2), "throughput_narratives_per_s": round(thr, 1),
            "peak_vram_mb": round(peak_inf, 0), "peak_train_vram_mb": round(peak_train, 0),
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    json.dump(history, open(out / "history.json", "w"), indent=2)

    (out / "model").mkdir(exist_ok=True)
    if args.mode == "lora":
        model.save_pretrained(out / "model")
    else:
        torch.save(torch.load(out / "best_trainable.pt"), out / "model" / "trainable_weights.pt")
    tok.save_pretrained(out / "model")
    (out / "best_trainable.pt").unlink()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(h.epoch, h.train_loss, "o-", label="train"); ax[0].plot(h.epoch, h.val_loss, "s-", label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy loss"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(h.epoch, h.val_macro_f1, "o-", color="C2"); ax[1].set_xlabel("epoch"); ax[1].set_title("Validation macro-F1")
    fig.suptitle(out.name); fig.tight_layout(); fig.savefig(out / "loss_curves.png", dpi=200); plt.close(fig)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
