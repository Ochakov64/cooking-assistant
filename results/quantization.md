# Quantization results (Rubik Pi 3, 2026-11-03)

Everything was quantized on the board with `quantization/quantize.sh`, starting from the full-precision downloads.
Speeds were measured on the four Cortex-A78 cores with 4 threads unless noted. These are small tests:
- **Speech-to-text:** one 15 s clip, run twice.
- **LLM speed:** llama-bench with a 256-token prompt and 64 generated tokens, 2 runs.
- **Brain answers:** 4 questions, 2 of which need the camera.

The full evaluation (cooking-text perplexity, more questions, kitchen recordings) is still to do.

## Brain: Qwen3-4B (llama.cpp b11913)

| Format | File size | Prompt reading (tok/s) | Generation (tok/s) | Peak RSS* |
|---|---|---|---|---|
| BF16 (original) | 8.05 GB | does not fit in the board's 7.1 GiB RAM | | |
| **Q8_0** (8-bit baseline) | 4.28 GB | 21.3 | 3.53 | 6.0 GB |
| **Q4_K_M** (4-bit) | 2.50 GB | 25.1 | 5.99 | 5.0 GB |
| **Q4_0 --pure** (4-bit) | 2.27 GB | 33.9 | 6.56 | 4.5 GB |
| Q4_0 --pure on the Adreno GPU | 2.27 GB | 50.0 | 5.89 | (GPU memory is not in RSS) |

\* This is the maximum RSS of llama-bench. It includes the memory-mapped model file, so it overstates what the model
needs. A cleaner memory measurement will come with the LLM benchmark script.

Going from 8-bit to 4-bit (Q4_K_M) makes the file 1.7× smaller and generation 1.7× faster.
- **On the GPU:** Q4_0 reads prompts 1.5× faster than on the CPU, but generates slightly slower.
- **On the CPU:** Q4_0 is the fastest format.

### Brain answers

From `assistant/brain.py --live` on the CPU, with a fake camera:

| | Q8_0 | Q4_K_M |
|---|---|---|
| First token | 1.4–2.6 s | 1.0–2.6 s |
| First sentence | 4.4–6.2 s | 3.9–6.1 s |
| Chose correctly between looking and answering | 4/4 | 4/4 |

### Cost of quantizing on the board

| Output | Time | Peak RAM |
|---|---|---|
| Q8_0 | 17 s | 2.7 GB |
| Q4_K_M | 79 s | 2.6 GB |
| Q4_0 | 16 s | 2.6 GB |

## Speech-to-text: Parakeet TDT 0.6B v2

sherpa-onnx 1.13.8 runs the model; onnxruntime 1.31.1 did the quantizing. The method is dynamic int8, with the same
settings as sherpa-onnx's published int8 version.

| Version | Encoder size | Real-time factor | Peak RAM | Transcript |
|---|---|---|---|---|
| fp32 (baseline) | 2.48 GB | 0.212 | 2.53 GB | reference |
| int8, sherpa-onnx release | 652 MB | 0.077 | 1.14 GB | identical |
| **int8, quantized here** | 652 MB | 0.076 | 1.08 GB | identical |

**Result:** int8 is 2.8× faster and uses 2.3× less RAM, with an identical transcript.

**Cost:** quantizing took 28 s but peaked at about 6 GB of RAM. The first attempt was killed for running out of memory;
it finished with a temporary 8 GB swap file.
