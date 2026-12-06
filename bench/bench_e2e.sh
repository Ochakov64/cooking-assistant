#!/usr/bin/env bash
# Whole-assistant benchmark on the board: replays the spoken test session (data/voice) through assistant/main.py for
# each brain version, with the vision model on the GPU and looks answered from the session's photos instead of the
# camera. Nothing is played (--speaker none); "voice starts" is when the first sentence is ready to play.
# usage: bench/bench_e2e.sh [voice ...]          default voices: Samantha Rishi
#        BRAINS="Q4_0 Q4_0-imat" bench/bench_e2e.sh    other brain versions (models/llm/Qwen3-4B-<version>.gguf)
# results: results/logs/turns.csv (every turn), results/logs/e2e.log (scores), results/logs/mem.log (memory)
set -euo pipefail
cd "$(dirname "$0")/.."
voices=${*:-Samantha Rishi}
# Q8_0 is left out: it gets killed for lack of memory next to the speech and vision models (results/logs/e2e.log)
brains=${BRAINS:-Q4_K_M Q4_0 Q4_0-imat}
assistant/serve.sh 8081 /tmp/vlm.log --device GPUOpenCL -ngl 99 -np 1 -c 2048 --jinja --chat-template-kwargs '{"enable_thinking":false}' --image-max-tokens 256 \
  -m models/vlm/VisionPsy2-850M-q8_0.gguf --mmproj models/vlm/mmproj-VisionPsy2-850M-q8.gguf
for brain in $brains; do
  assistant/serve.sh 8080 /tmp/llm.log --device none -np 2 -kvu -c 2048 --cache-ram 512 --jinja -m models/llm/Qwen3-4B-$brain.gguf
  echo "brain $brain" >> results/logs/mem.log
  for voice in $voices; do  # main.py has exited by the time mem.sh runs, so its own peak RAM is logged here
    /usr/bin/time -f "main.py ($voice) peak RAM %M KB" -a -o results/logs/mem.log \
      .venv/bin/python assistant/main.py --replay data/voice/$voice/*.wav --frames data/voice/frames --speaker none \
      --tag "$brain/$voice" > /tmp/e2e-$brain-$voice.log 2>&1
  done
  bench/mem.sh >> results/logs/mem.log
done
pkill -x llama-server || true
echo "== $(date '+%F %T') voices: $voices" >> results/logs/e2e.log
for brain in $brains; do .venv/bin/python bench/score_turns.py "$brain/"; done | tee -a results/logs/e2e.log
