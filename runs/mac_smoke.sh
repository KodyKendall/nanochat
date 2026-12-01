#!/bin/bash
# Mac (MPS) smoke test: proves the full pipeline runs end to end. Not for quality.
set -e
cd "$(dirname "$0")/.."
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
source .venv/bin/activate
python -m nanochat.dataset -n 8
python -m scripts.tok_train --max-chars=2000000000
python -m scripts.tok_eval
python -m scripts.base_train --depth=6 --head-dim=64 --window-pattern=L \
  --max-seq-len=512 --device-batch-size=32 --total-batch-size=16384 \
  --eval-every=100 --eval-tokens=524288 --core-metric-every=-1 \
  --sample-every=250 --num-iterations=${ITERS:-1000} --run=dummy
python -m scripts.chat_sft --eval-every=200 --eval-tokens=524288 --num-iterations=${SFT_ITERS:-300} --run=dummy
python -m scripts.chat_cli -p "What is the capital of France?"
