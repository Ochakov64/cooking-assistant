#!/usr/bin/env bash
# Brain quality after quantization. Quality doesn't depend on the hardware, so this runs on any machine with the same
# llama.cpp build (it ran on a Mac: the full BF16 model doesn't fit in the board's RAM).
#   1. Calibration: an importance matrix (imatrix) from the BF16 model reading cooking text, so the quantizer rounds the
#      weights that matter most for cooking language more carefully. Then imatrix versions of the 4- and 3-bit files.
#   2. Every version vs BF16 on held-out cooking text: perplexity, KL divergence, and how often the most likely next
#      token is the same as BF16's. Plus perplexity on WikiText-2 (standard English, not cooking).
# Cooking text: The Boston Cooking-School Cook Book (Fannie Farmer, 1896, public domain, Project Gutenberg #65061);
# first 70% calibrates, last 30% evaluates, so no evaluation text is seen during calibration.
# usage: quantization/quality.sh        (results: results/logs/quality.log)
set -euo pipefail
cd "$(dirname "$0")/.."
B=llama.cpp/bin L=models/llm T=data/text log=results/logs/quality.log
mkdir -p $T results/logs

if [ ! -e $T/cook-eval.txt ]; then
  curl -fsSL -A "Mozilla/5.0" https://gutenberg.pglaf.org/cache/epub/65061/pg65061.txt |
    sed -n '/\*\*\* START OF/,/\*\*\* END OF/p' | sed '1d;$d' > $T/cookbook.txt
  n=$(wc -l < $T/cookbook.txt)
  head -n $((n * 7 / 10)) $T/cookbook.txt > $T/cook-calib.txt
  tail -n +$((n * 7 / 10 + 1)) $T/cookbook.txt > $T/cook-eval.txt
fi
if [ ! -e $T/wiki.test.raw ]; then
  curl -fsSL -o /tmp/wikitext-2.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  unzip -p /tmp/wikitext-2.zip wikitext-2-raw/wiki.test.raw > $T/wiki.test.raw
fi

[ -e quantization/imatrix-cooking.gguf ] ||
  $B/llama-imatrix -m $L/Qwen3-4B-BF16.gguf -f $T/cook-calib.txt -o quantization/imatrix-cooking.gguf -c 512 --chunks 100 \
    > results/logs/imatrix.log 2>&1
q() {  # q <type> <name> [llama-quantize options]
  [ -e $L/Qwen3-4B-$2.gguf ] || $B/llama-quantize "${@:3}" $L/Qwen3-4B-BF16.gguf $L/Qwen3-4B-$2.gguf $1 > /dev/null 2>&1
}
q Q4_K_M Q4_K_M-imat --imatrix quantization/imatrix-cooking.gguf
q Q4_0 Q4_0-imat --pure --imatrix quantization/imatrix-cooking.gguf
q Q3_K_M Q3_K_M
q Q3_K_M Q3_K_M-imat --imatrix quantization/imatrix-cooking.gguf

# KL divergence needs BF16's full next-token probabilities saved first (about 8 GB for 50 chunks of 512 tokens).
ppl() { $B/llama-perplexity -c 512 "$@" 2>&1; }
[ -e /tmp/bf16-cook.kld ] || ppl -m $L/Qwen3-4B-BF16.gguf -f $T/cook-eval.txt --chunks 50 --kl-divergence-base /tmp/bf16-cook.kld > /dev/null
echo "== $(date) llama.cpp $($B/llama-server --version 2>&1 | grep -o 'build [0-9]*')" >> $log
for m in BF16 Q8_0 Q4_K_M Q4_K_M-imat Q4_0 Q4_0-imat Q3_K_M Q3_K_M-imat; do
  size=$(du -k $L/Qwen3-4B-$m.gguf | cut -f1)
  wiki=$(ppl -m $L/Qwen3-4B-$m.gguf -f $T/wiki.test.raw --chunks 150 | grep -o 'Final estimate: PPL = [0-9.]*' | grep -o '[0-9.]*$')
  cook=$(ppl -m $L/Qwen3-4B-$m.gguf -f $T/cook-eval.txt --chunks 50 --kl-divergence-base /tmp/bf16-cook.kld --kl-divergence |
    grep -E '^(Mean PPL\(Q\) +:|Mean    KLD|Same top p)' | tr -s ' ' | tr '\n' ';')
  echo "$m	${size}KB	wiki_ppl=$wiki	$cook" >> $log
done
tail -9 $log
