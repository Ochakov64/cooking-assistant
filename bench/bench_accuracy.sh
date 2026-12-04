#!/usr/bin/env bash
# Answer accuracy (bench/bench_accuracy.py) of each brain version on the board.
# usage: bench/bench_accuracy.sh          BRAINS="Q8_0 Q4_0-imat" bench/bench_accuracy.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for brain in ${BRAINS:-Q8_0 Q4_K_M Q4_0 Q4_0-imat}; do
  assistant/serve.sh 8080 /tmp/llm.log --device none -np 1 -c 4096 --jinja -m models/llm/Qwen3-4B-$brain.gguf
  .venv/bin/python bench/bench_accuracy.py "$brain"
done
