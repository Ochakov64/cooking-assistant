# First component measurements (Rubik Pi 3, 2026-10-27)

Smoke tests only, not the final evaluation: STT on 3 runs of the model's sample clip, the VLM on 8 questions about
4 Wikimedia photos (data/vlm_smoke, not committed). Measured while other installs were running on the board.
Everything was pinned to the Cortex-A78 cores (4-7) with 4 threads; llama.cpp b11913 (Snapdragon build).

## Speech-to-text (Parakeet TDT 0.6B v2, sherpa-onnx 1.13.8, CPU)
| weights | real-time factor | load | peak RAM |
|---|---|---|---|
| int8 | 0.078 (12.8x faster than real time) | 3.4 s | 1.05 GB |
| fp16 | 0.225 | 7.4 s | 3.73 GB |

## Text-to-speech (Piper en_US-lessac-medium, CPU, 2 threads)
| weights | time for 4 s of speech | real-time factor |
|---|---|---|
| fp32 | 0.58 s | 0.144 |
| int8 | 0.98 s | 0.241 (int8 is slower on this CPU) |

## Vision (SmolVLM2, Q8_0 weights, -np 1 -c 1024, one new image per question)
| model | image encoder | device | accuracy | time per look | peak memory (CPU + GPU) |
|---|---|---|---|---|---|
| 500M | f16 | GPU | 7/8 | 3.14 s | 523 MB CPU (GPU not yet counted) |
| 500M | Q8_0 | GPU | 7/8 | 2.95 s | 327 + 993 = 1.32 GB |
| 500M | Q8_0 | CPU | 7/8 | 5.84 s | 1.08 GB |
| 2.2B | Q8_0 | GPU | 8/8 | 37.0 s | 1771 + 2477 = 4.25 GB |

GPU memory is read from kgsl (/sys/class/kgsl/kgsl/proc/PID/kernel_max); process RSS alone misses it.

## LLM (Qwen3-4B, Qwen's official Q4_K_M as a stand-in until our own quantizations exist)
| device | prompt reading | generation |
|---|---|---|
| CPU | 26.5 tok/s | 5.76 tok/s |
| GPU (OpenCL) | 29.4 tok/s | 4.35 tok/s (Q4_K isn't an Adreno-optimized format; Q4_0 is) |

Brain live test (CPU, prompt cache warmed): first token 0.8-1.7 s; first spoken sentence 3.9-4.7 s for answers,
6-9 s when it decides to LOOK (fake camera, so add ~3 s for the real VLM).
