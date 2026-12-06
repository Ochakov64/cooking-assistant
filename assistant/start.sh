#!/usr/bin/env bash
# Starts the brain (Qwen3-4B, calibrated 4-bit, on the CPU) and the vision model (VisionPsy2-850M, on the GPU), then the assistant.
# Arguments go to main.py, e.g.  assistant/start.sh --no-camera --mic plughw:0,2
# BRAIN=models/llm/<other>.gguf picks another brain.
set -euo pipefail
cd "$(dirname "$0")/.."
BRAIN=${BRAIN:-models/llm/Qwen3-4B-Q4_0-imat.gguf}
# 2048 tokens of context is ~3x the longest prompt seen (570); with 4096 the brain was killed for lack of
# memory next to the vision model and the camera service (2026-12-06).
# Two slots sharing that cache (-np 2 -kvu): the check after a look gets its own, so the conversation's cached
# prompt survives it.
assistant/serve.sh 8080 /tmp/llm.log --device none -np 2 -kvu -c 2048 --cache-ram 512 --jinja -m "$BRAIN"
if [[ " $* " != *" --no-camera "* ]]; then
  assistant/serve.sh 8081 /tmp/vlm.log --device GPUOpenCL -ngl 99 -np 1 -c 2048 --jinja --chat-template-kwargs '{"enable_thinking":false}' --image-max-tokens 256 \
    -m models/vlm/VisionPsy2-850M-q8_0.gguf --mmproj models/vlm/mmproj-VisionPsy2-850M-q8.gguf
fi
exec .venv/bin/python assistant/main.py "$@"
