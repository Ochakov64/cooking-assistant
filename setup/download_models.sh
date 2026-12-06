#!/usr/bin/env bash
# Downloads every model the assistant and benchmarks use into models/ (gitignored).
# Re-runnable: finished files are skipped, partial ones resume.
set -euo pipefail
mkdir -p "$(dirname "$0")/../models" && cd "$(dirname "$0")/../models"

get() {  # get <out-path> <url>
  [ -e "$1" ] && return
  mkdir -p "$(dirname "$1")"
  curl -fL --retry 5 -C - -o "$1.part" "$2" && mv "$1.part" "$1"
}
sherpa() {  # sherpa <dir> <release-tag> <archive.tar.bz2>; no bzip2 on the board, so python unpacks
  local dir=$1 tag=$2 tarball=$3
  get "$dir/$tarball" "https://github.com/k2-fsa/sherpa-onnx/releases/download/$tag/$tarball"
  # an interrupted unpack leaves a partial folder; delete it and re-run
  [ -d "$dir/${tarball%.tar.bz2}" ] || python3 -c "import sys,tarfile; tarfile.open(sys.argv[1]).extractall(sys.argv[2], filter=\"data\")" "$dir/$tarball" "$dir"
}
hf() { get "$1/$3" "https://huggingface.co/$2/resolve/main/$3"; }  # hf <dir> <repo> <file>

# Speech (sherpa-onnx): voice activity detection, STT int8 + fp16 + fp32, TTS normal + int8
get vad/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
sherpa stt asr-models sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
sherpa stt asr-models sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16.tar.bz2
# STT fp32 (Hugging Face only, not in the GitHub release): the input for your own int8 quantization in quantization/
for f in encoder.onnx encoder.weights decoder.onnx joiner.onnx tokens.txt; do
  hf stt/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp32 csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2 $f
done
sherpa tts tts-models vits-piper-en_US-lessac-medium.tar.bz2
sherpa tts tts-models vits-piper-en_US-lessac-medium-int8.tar.bz2

# Vision: VisionPsy2-850M (main, since 2026-12-06), SmolVLM2-500M (before) and 2.2B (accuracy comparison)
hf vlm qvac/VisionPsy2-850M-GGUF VisionPsy2-850M-q8_0.gguf
hf vlm qvac/VisionPsy2-850M-GGUF mmproj-VisionPsy2-850M-q8.gguf
hf vlm ggml-org/SmolVLM2-500M-Video-Instruct-GGUF SmolVLM2-500M-Video-Instruct-Q8_0.gguf
hf vlm ggml-org/SmolVLM2-500M-Video-Instruct-GGUF mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf
hf vlm ggml-org/SmolVLM2-500M-Video-Instruct-GGUF mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf
hf vlm ggml-org/SmolVLM2-2.2B-Instruct-GGUF SmolVLM2-2.2B-Instruct-Q8_0.gguf
hf vlm ggml-org/SmolVLM2-2.2B-Instruct-GGUF mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf

# LLM: full-precision BF16 inputs for the quantization experiments in quantization/
hf llm unsloth/Qwen3-4B-GGUF Qwen3-4B-BF16.gguf
hf llm unsloth/Qwen3-8B-GGUF Qwen3-8B-BF16.gguf
echo "all models downloaded"
