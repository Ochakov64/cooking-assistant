#!/usr/bin/env bash
# Our own versions of the vision model (VisionPsy2-850M), from its original weights (BF16 safetensors,
# qvac/VisionPsy2-850M at a fixed revision): converted to GGUF with the converter of the llama.cpp version the board
# runs (b11913), then quantized the same way as the brain. The converter needs PyTorch, so this runs on the Mac;
# the outputs are copied to the board's models/vlm/.
# Re-runnable: finished outputs are skipped. Logs in results/logs/convert-vlm-*.log and quantize-vlm-*.log.
# usage: quantization/quantize_vlm.sh        (needs uv: https://docs.astral.sh/uv/)
set -euo pipefail
cd "$(dirname "$0")/.."
V=models/vlm hf=models/vlm/VisionPsy2-850M-hf src=models/vlm/llama.cpp-b11913-src
rev=b7281d837ca9cc9e76c956cdb37ee050ad0fffe8
mkdir -p results/logs "$hf" "$src"

if [ ! -e "$hf/model.safetensors" ]; then
  for f in config.json generation_config.json preprocessor_config.json video_preprocessor_config.json tokenizer.json \
           tokenizer_config.json chat_template.jinja README.md ATTRIBUTIONS.md model.safetensors; do
    curl -sSfL -o "$hf/$f.part" "https://huggingface.co/qvac/VisionPsy2-850M/resolve/$rev/$f"
    mv "$hf/$f.part" "$hf/$f"
  done
fi
# Hugging Face's checksum of the weights at that revision
echo "bdf263427062f5db29127a40411503cdb52a9b57a30d972c4f5a77c323c90de3  $hf/model.safetensors" | shasum -a 256 -c -

[ -e "$src/convert_hf_to_gguf.py" ] ||
  curl -sSfL https://github.com/ggml-org/llama.cpp/archive/refs/tags/b11913.tar.gz | tar -xz -C "$src" --strip-components=1

convert() {  # convert <out.gguf> <converter options>: the original weights -> GGUF
  local out=$V/$1
  shift
  [ -e "$out" ] && return
  uv run -q --no-project --python 3.12 --with-requirements "$src/requirements/requirements-convert_hf_to_gguf.txt" \
    python "$src/convert_hf_to_gguf.py" "$hf" --outfile "$out.part" "$@" > "results/logs/convert-vlm-$(basename "$out" .gguf).log" 2>&1
  mv "$out.part" "$out"
}
convert VisionPsy2-850M-own-BF16.gguf --outtype bf16 --no-mtp     # language model, full precision (as published)
convert mmproj-VisionPsy2-850M-own-F16.gguf --outtype f16 --mmproj  # image encoder, 16-bit
convert mmproj-VisionPsy2-850M-own-Q8_0.gguf --outtype q8_0 --mmproj  # image encoder, 8-bit

quant() {  # quant <type> [llama-quantize options]: the full-precision language model -> <type>
  local out=$V/VisionPsy2-850M-own-$1.gguf type=$1
  shift
  [ -e "$out" ] && return
  llama.cpp/bin/llama-quantize "$@" "$V/VisionPsy2-850M-own-BF16.gguf" "$out.part" "$type" \
    > "results/logs/quantize-vlm-$type.log" 2>&1
  mv "$out.part" "$out"
}
quant Q8_0           # 8-bit: what the assistant used so far (downloaded)
quant Q4_K_M         # 4-bit k-quant
quant Q4_0 --pure    # plain 4-bit in every tensor: the format the Adreno GPU kernels are written for
echo done
