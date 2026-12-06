#!/usr/bin/env bash
# Energy on the board for each brain version: power with both models loaded and nothing asked, then while one voice of
# the spoken test session replays (the same turns as bench_e2e.sh, back to back, nothing played). The answering run
# includes main.py loading the speech models once at the start.
# usage: bench/energy.sh [voice]          default voice: Samantha
#        BRAINS="Q4_0 Q4_0-imat" bench/energy.sh
# results: results/logs/energy.log (the turns also go to results/logs/turns.csv, tagged energy-<brain>/<voice>)
set -euo pipefail
cd "$(dirname "$0")/.."
voice=${1:-Samantha}
# Q8_0 is left out: it gets killed for lack of memory next to the speech and vision models (results/logs/e2e.log)
brains=${BRAINS:-Q4_K_M Q4_0 Q4_0-imat}
log=results/logs/energy.log
wavs=(data/voice/$voice/*.wav)
assistant/serve.sh 8081 /tmp/vlm.log --device GPUOpenCL -ngl 99 -np 1 -c 2048 --jinja --chat-template-kwargs '{"enable_thinking":false}' --image-max-tokens 256 \
  -m models/vlm/VisionPsy2-850M-q8_0.gguf --mmproj models/vlm/mmproj-VisionPsy2-850M-q8.gguf
echo "== $(date '+%F %T') voice: $voice, ${#wavs[@]} answers" >> $log
for brain in $brains; do
  assistant/serve.sh 8080 /tmp/llm.log --device none -np 2 -kvu -c 2048 --cache-ram 512 --jinja -m models/llm/Qwen3-4B-$brain.gguf
  echo "$brain idle:      $(.venv/bin/python bench/power.py --idle 30)" | tee -a $log
  .venv/bin/python bench/power.py --answers ${#wavs[@]} -- .venv/bin/python assistant/main.py --replay "${wavs[@]}" \
    --frames data/voice/frames --speaker none --tag "energy-$brain/$voice" > /tmp/energy-$brain.log 2>&1
  echo "$brain answering: $(tail -1 /tmp/energy-$brain.log)" | tee -a $log
done
pkill -x llama-server || true
