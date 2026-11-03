#!/usr/bin/env bash
# Quantizes the brain (Qwen3-4B, llama.cpp GGUF) and speech-to-text (Parakeet TDT 0.6B v2, ONNX) on the board,
# starting from the full-precision files that setup/download_models.sh fetches.
# Re-runnable: finished outputs are skipped. Time and peak RAM of each step are appended to results/logs/quantize.log.
# usage: quantization/quantize.sh
set -euo pipefail
cd "$(dirname "$0")/.."
L=models/llm S=models/stt log=results/logs/quantize.log
mkdir -p results/logs

timed() { /usr/bin/time -f "  %e s, peak RAM %M KB" -a -o "$log" "$@"; }

llm() {  # llm <type> [llama-quantize options]: Qwen3-4B BF16 -> Qwen3-4B-<type>.gguf
  local type=$1 out=$L/Qwen3-4B-$1.gguf
  shift
  [ -e "$out" ] && return
  echo "Qwen3-4B BF16 -> $type $*" >> "$log"
  timed llama.cpp/bin/llama-quantize "$@" "$L/Qwen3-4B-BF16.gguf" "$out.part" "$type" > "results/logs/quantize-$type.log" 2>&1
  mv "$out.part" "$out"
}
llm Q8_0          # 8-bit, one scale per 32 weights: the baseline
llm Q4_K_M        # 4-bit k-quant (a few sensitive tensors at 6-bit): best 4-bit quality on the CPU
llm Q4_0 --pure   # plain 4-bit in every tensor: the format llama.cpp's Adreno OpenCL kernels are tuned for

# Speech-to-text: dynamic int8. Weights are stored as int8; activations are quantized on the fly per input, so no
# calibration data is needed. Same settings as sherpa-onnx's own int8 release (unsigned for the encoder).
# Peaks at ~6 GB RAM, more than the board has free, so it gets OOM-killed without swap. Temporary swap:
#   sudo fallocate -l 8G /swap-quantize && sudo chmod 600 /swap-quantize && sudo mkswap /swap-quantize && sudo swapon /swap-quantize
#   ...run this script...;  sudo swapoff /swap-quantize && sudo rm /swap-quantize
src=$S/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp32 dst=$S/parakeet-tdt-0.6b-v2-int8-own
if [ ! -e "$dst/tokens.txt" ]; then
  mkdir -p "$dst"
  echo "Parakeet fp32 -> int8 (dynamic)" >> "$log"
  timed .venv/bin/python - "$src" "$dst" <<'EOF'
import sys
from onnxruntime.quantization import QuantType, quantize_dynamic
src, dst = sys.argv[1:]
for m in ["encoder", "decoder", "joiner"]:
    quantize_dynamic(f"{src}/{m}.onnx", f"{dst}/{m}.int8.onnx",
                     weight_type=QuantType.QUInt8 if m == "encoder" else QuantType.QInt8)
EOF
  cp "$src/tokens.txt" "$dst/"  # copied last, so an interrupted run is redone
fi
echo "done" >> "$log"
