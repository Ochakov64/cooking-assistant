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

## Question and answer, end to end (text chat, no camera)

`assistant/chat.py` while cooking scrambled eggs. There were 5 spoken questions (macOS `say` voice, 1.3–2.2 s each), such as
"Is this the correct way of cooking eggs?" and "Why are my eggs watery?". Speech-to-text used Parakeet int8.
Times run from the end of the question to the first full sentence of the answer, the point where speech output can
start. The table gives medians, with the range in brackets.

| Brain | Speech-to-text | First token | First sentence | Whole answer | RAM still free with the brain loaded |
|---|---|---|---|---|---|
| Q8_0, CPU | 0.3–0.5 s | 2.6 s | **7.9 s** (7.0–8.6) | 7.9 s | 1.1 GB |
| Q4_K_M, CPU | 0.5–0.7 s | 2.2 s | **4.8 s** (3.0–5.4) | 5.7 s | 2.8 GB |
| **Q4_0, CPU** | 0.6–0.8 s | 1.8 s | **4.0 s** (3.9–4.8) | 4.8 s | 3.0 GB |
| Q4_0, Adreno GPU | 0.3–0.7 s | 1.5 s | **5.1 s** (4.1–5.6) | 5.1 s | 2.2 GB |

- **Voice commands:** "Next step" takes 0.2–0.4 s in total, because it skips the LLM.
- **GPU:** these questions are short and the system prompt is already cached, so prompt reading matters little.
  Generation speed decides the time, and on the GPU it is slightly slower than on the CPU.
- **Not included yet:** voice-activity detection waiting for silence, text-to-speech, and the camera for questions
  that need it.

## Vision: VisionPsy2-850M, our own versions (2026-12-06)

`quantization/quantize_vlm.sh` starts from the original weights (BF16 safetensors, `qvac/VisionPsy2-850M` revision
b7281d8, checked against Hugging Face's SHA-256), converts them with llama.cpp b11913's converter (the version on the
board) and quantizes the language model with `llama-quantize`. The whole run took 43 s on the Mac.

| File | Size | Tensors |
|---|---|---|
| Language model, BF16 (full precision) | 1517 MB | 187 BF16, 133 F32 |
| Language model, Q8_0 | 812 MB | 187 Q8_0, 133 F32 |
| Language model, Q4_K_M | 529 MB | 162 Q4_K, 25 Q6_K, 133 F32 |
| Language model, Q4_0 (`--pure`) | 436 MB | 187 Q4_0, 133 F32 |
| Image encoder, F16 | 205 MB | 52 F16, 102 F32 |
| Image encoder, Q8_0 | 116 MB | 50 Q8_0, 104 F32 |

**Against the downloaded 8-bit files** (`qvac/VisionPsy2-850M-GGUF`), which the assistant used until now:
- Language model: 308 of 320 tensors are byte-identical. In the other 12, every quantized weight decodes to the same
  value; 20 of the 176 values in 11 `ssm_a` tensors differ in the last bit (at most 1e-7 relative).
- Image encoder: 152 of 154 tensors are identical; the patch embedding is F32 in ours, F16 in theirs.

**Answers** (Mac, Metal, same server settings as the board; greedy decoding). The 8 test questions
(`data/vlm_smoke`) and one-sentence descriptions of 7 frames from the board's camera, with the assistant's describe
prompt. Raw answers: [logs/vlm-own-compare.json](logs/vlm-own-compare.json).

| Version (language model + image encoder) | Right (8 questions) | Same answer as full precision: questions | Same description as full precision (7 frames) |
|---|---|---|---|
| BF16 + F16 | 8/8 | 8/8 | 7/7 |
| Q8_0 + Q8_0, ours | 8/8 | 7/8 | 5/7 |
| Q8_0 + Q8_0, downloaded | 8/8 | 7/8 | 5/7 |
| Q4_K_M + Q8_0 | 8/8 | 7/8 | 0/7 |
| Q4_0 + Q8_0 | 8/8 | 5/8 | 0/7 |

- "Same answer" is the exact text. The question answers that differ from full precision: Q8_0 "No, they are not
  burnt black." for "No"; Q4_K_M "asparagus" for "Asparagus"; Q4_0 "No, they are not burnt black; they are golden
  brown." for "No", "Brown and white." for "brown", "Pasta" for "pasta".
- Ours and the downloaded 8-bit gave the same text for all 15 inputs.
- The whole egg in its shell in the pan (`crop.jpg`): BF16, both Q8_0 and Q4_K_M said "light brown"; Q4_0 said "a
  smooth yellow color".
- Speed and memory on the board: not measured yet.
