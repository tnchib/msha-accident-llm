#!/usr/bin/env bash
# Run every GPU experiment on any Linux machine with an NVIDIA GPU
# (for example a cloud GPU instance). Same experiments as notebooks/kaggle_run_all.ipynb.
#
#   cd msha-accident-llm
#   nohup bash run_all.sh > run.log 2>&1 &      # keeps running if you close the browser tab
#   tail -f run.log                             # watch progress (Ctrl+C stops watching, not the run)
#
# Safe to re-run: finished experiments are skipped. At the end you get results.zip,
# qwen05_lora_adapter.zip and retrieval_index.zip in this folder (the same files Kaggle produces).
set -u
cd "$(dirname "$0")"
PY=$(command -v python || command -v python3)

if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU found - switch the machine to a GPU first."; exit 1; }
  $PY -m pip install -q "transformers>=4.45" "peft>=0.12" "accelerate>=0.30" pandas scipy scikit-learn matplotlib tabulate joblib faiss-cpu
  $PY -m pip uninstall -y -q torchao 2>/dev/null || true   # an old torchao breaks peft's LoRA; this project doesn't use it
  $PY -c "import torch, transformers, peft; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__)"
fi

run () {   # run NAME DONE_FILE COMMAND...
  local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "[$name] already done, skipping"; return 0; fi
  echo; echo "===== $name   $(date '+%H:%M:%S') ====="
  "$@" || echo "!!! [$name] exited with an error"
  if [ -f "$done" ]; then echo "[$name] finished $(date '+%H:%M:%S')"; else echo "!!! [$name] did not finish - moving on"; fi
}

# D first: the main model
run qwen05_lora results/qwen05_lora/outputs.npz \
  $PY src/train_classifier.py --model Qwen/Qwen2.5-0.5B --mode lora --epochs 2 --batch_size 16 --out results/qwen05_lora
run gpt2_last_block results/gpt2_last_block/outputs.npz \
  $PY src/train_classifier.py --model gpt2 --mode last_block --epochs 3 --out results/gpt2_last_block
run retrieval results/embed_knn/outputs.npz \
  $PY src/retrieval.py --data data/processed --out results/retrieval --knn_out results/embed_knn
run zeroshot_qwen15 results/zeroshot_qwen15/outputs.npz \
  $PY src/zero_shot.py --model Qwen/Qwen2.5-1.5B-Instruct --n_test 3000 --n_val 1000 --out results/zeroshot_qwen15
if [ -f results/retrieval/neighbors.npz ]; then
  run rag5_qwen15 results/rag5_qwen15/outputs.npz \
    $PY src/zero_shot.py --model Qwen/Qwen2.5-1.5B-Instruct --rag results/retrieval/neighbors.npz --k_shots 5 \
        --n_test 3000 --n_val 1000 --out results/rag5_qwen15
fi
run gpt2_head results/gpt2_head/outputs.npz \
  $PY src/train_classifier.py --model gpt2 --mode head --epochs 2 --out results/gpt2_head

# Router eval (done = the summary has the LLM row as well as the rules row)
if $PY -c "import json,sys; sys.exit(0 if len(json.load(open('results/router_eval/router_eval.json')).get('summary', [])) >= 2 else 1)" 2>/dev/null; then
  echo "[router_eval] already done, skipping"
else
  echo; echo "===== router_eval   $(date '+%H:%M:%S') ====="
  $PY src/eval_router.py --llm Qwen/Qwen2.5-1.5B-Instruct --out results/router_eval || echo "!!! [router_eval] exited with an error"
fi

# Evaluate + compare every run that has outputs
runs=$(for d in results/*/; do [ -f "${d}outputs.npz" ] && printf '%s ' "${d%/}"; done)
echo; echo "===== evaluate + compare: $runs ====="
$PY src/evaluate.py --data data/processed --run $runs
$PY src/compare.py --out results/comparison --runs $runs
cat results/retrieval/retrieval_metrics.json 2>/dev/null; echo
cat results/comparison/comparison.md 2>/dev/null; echo

# Package (python zip, so the `zip` command is not needed)
$PY - <<'EOF'
import os, zipfile
def pack(zname, roots, keep=lambda p: True):
    n = 0
    with zipfile.ZipFile(zname, 'w', zipfile.ZIP_DEFLATED) as z:
        for root in roots:
            if os.path.isfile(root):
                z.write(root); n += 1; continue
            for d, _, files in os.walk(root):
                for f in files:
                    p = os.path.join(d, f)
                    if keep(p): z.write(p); n += 1
    print(f'{zname}: {n} files, {os.path.getsize(zname) / 1e6:.1f} MB')
pack('results.zip', ['results'],
     keep=lambda p: f'{os.sep}model{os.sep}' not in p and not p.endswith('index_embeddings.npy'))
if os.path.isdir('results/qwen05_lora/model'):
    pack('qwen05_lora_adapter.zip', ['results/qwen05_lora/model'])
if os.path.exists('results/retrieval/index_embeddings.npy'):
    pack('retrieval_index.zip', ['results/retrieval/index_embeddings.npy'])
EOF
echo "ALL DONE $(date)"
