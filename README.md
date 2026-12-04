# Personal Cooking Assistant

A hands-free cooking assistant that runs entirely on a **Rubik Pi 3** (Qualcomm QCS6490), with no cloud. You talk
to it through a headset while you cook. It reads the recipe step by step, answers questions, and when a question
needs eyes ("are my eggs done?") it decides by itself to look through the camera.

EC590D course project.

## How it works

```mermaid
flowchart LR
    mic([Headset mic]) --> vad[Speech detection<br/>Silero VAD]
    vad --> stt[Speech-to-text<br/>Parakeet TDT 0.6B v2<br/>int8, CPU]
    stt --> fast{"Command?<br/>next / back / repeat /<br/>ingredients / let's make X"}
    fast -- "yes: no LLM" --> tts
    fast -- no --> brain[Brain<br/>Qwen3-4B, 4-bit, CPU<br/>SAY / LOOK / RECIPE]
    brain <--> book[(Recipe book<br/>recipes.json)]
    brain -- "LOOK: is the egg set?" --> vlm[Vision model<br/>SmolVLM2-500M<br/>Adreno GPU]
    cam([Camera Module 3]) -- newest frame --> vlm
    vlm -- what it sees --> brain
    brain -- sentence by sentence --> tts[Text-to-speech<br/>Piper, CPU]
    tts --> ear([Headset earphones])
```

1. **Listening.** The headset mic streams into Silero VAD, which passes on each question once the cook has been quiet for
   0.4 s. Parakeet turns it into text.
2. **Commands skip the LLM.** "Next", "go back", "repeat", "ingredients" and "let's make pancakes" are matched directly
   and answered in well under a second.
3. **The brain decides.** Everything else goes to Qwen3-4B. A llama.cpp grammar forces its reply to start with one of
   three heads:
   - `SAY:` an answer, spoken as soon as each sentence is complete;
   - `LOOK:` a short question for the camera. The vision model answers it from the newest frame, and the brain then
     answers the cook. "Let me take a look" is spoken the moment the brain decides to look;
   - `RECIPE:` a dish to start. A dish with no saved recipe gets one written by the LLM (JSON-schema constrained) and
     saved to the recipe book.
4. **Speaking.** Piper synthesizes sentence N+1 while sentence N plays.

## Hardware

| Part | What |
|---|---|
| Board | Rubik Pi 3: Qualcomm QCS6490, 4× Cortex-A78 + 4× Cortex-A55, Adreno 643 GPU, 8 GB RAM (7.1 GB usable), Ubuntu 24.04 |
| Camera | Raspberry Pi Camera Module 3 on CAM1 (22-pin to 15-pin cable), through Qualcomm's `qtiqmmfsrc` GStreamer source. Fixed focus: this board has no driver for its focus motor |
| Audio | Wired headset (mic + earphones) on the board's 3.5 mm jack |

The board's Hexagon NPU isn't supported by llama.cpp, so the brain runs on the four fast A78 cores and the vision model
on the GPU.

## Setup (on the board)

```bash
git clone <this repo> ~/Desktop/590D && cd ~/Desktop/590D
setup/install.sh            # llama.cpp (Snapdragon build, pinned), Python env, GStreamer bindings
setup/download_models.sh    # speech detection, Parakeet, Piper, SmolVLM2, full-precision Qwen3-4B
quantization/quantize.sh    # Qwen3-4B -> 8-bit, 4-bit and calibrated 4-bit; Parakeet -> int8; all on the board
assistant/start.sh          # starts the brain and vision servers, then the assistant
```

- **Voice only (no camera):** `assistant/start.sh --no-camera`.
- **Text chat (type or record a question, read the answer):** `assistant/chat.py`.
- **Other headset devices:** `--mic` and `--speaker` take any ALSA device (see `arecord -L` / `aplay -L`).
- **Another brain:** `BRAIN=models/llm/Qwen3-4B-Q8_0.gguf assistant/start.sh`.
- **Calibration:** the calibrated 4-bit brain uses `quantization/imatrix-cooking.gguf`, an importance matrix made by
  `quantization/quality.sh` from the full-precision model reading cooking text. That step needs more RAM than the board
  has (it ran on a Mac), so the matrix is committed; the quantization itself runs on the board.

## On-device techniques

| Technique | Where | What it buys |
|---|---|---|
| **4-bit quantization** of the brain (llama.cpp Q4_0 / Q4_K_M) | `quantization/quantize.sh` | The full model (8.05 GB) doesn't fit in RAM; 4-bit is 2.27 GB and generates 1.9× faster than 8-bit |
| **Calibrated quantization** (importance matrix from cooking text) | `quantization/quality.sh` | 20–39% lower KL divergence from the full model at the same size and speed |
| **int8 quantization** of speech-to-text (ONNX Runtime dynamic) | `quantization/quantize.sh` | 2.8× faster, 2.3× less RAM, same word error rate |
| **Dynamic inference:** the LLM decides when to run the vision model; commands skip the LLM | `assistant/brain.py` | The vision model only runs for questions that need it; commands answer in under 1 s |
| **KV-cache prefill** of the recipe prompt while step 1 is read aloud | `Brain.warm_up` | A question only pays for its own tokens: first token in ~2 s instead of ~10 s |
| **Streaming:** sentence-by-sentence speech, synthesis overlapped with playback | `brain.sentences`, `tts.speak` | The voice starts after the first sentence, not the whole answer |
| **Hardware mapping:** brain pinned to the A78 cores, vision model on the Adreno GPU | `assistant/serve.sh`, `start.sh` | The two models don't compete for the same cores |

## Results

All speed and memory numbers are measured on the Rubik Pi 3 (4 threads on the A78 cores unless noted). Quality numbers
(perplexity, word error rate) don't depend on the hardware and were measured with the same model files on a Mac.
Details and raw logs: [results/quantization.md](results/quantization.md), [results/first_measurements.md](results/first_measurements.md),
[results/logs/](results/logs/).

### Brain: Qwen3-4B

| Version | File size | Generation | Prompt reading | Answer starts* |
|---|---|---|---|---|
| Full precision (BF16) | 8.05 GB | doesn't fit in 7.1 GB RAM | | |
| 8-bit (Q8_0) | 4.28 GB | 3.5 tokens/s | 21 tokens/s | 7.9 s |
| 4-bit (Q4_K_M) | 2.50 GB | 6.0 tokens/s | 25 tokens/s | 4.8 s |
| **4-bit (Q4_0)** | **2.27 GB** | **6.6 tokens/s** | 34 tokens/s | **4.0 s** |
| 4-bit (Q4_0), Adreno GPU | 2.27 GB | 5.9 tokens/s | 50 tokens/s | 5.1 s |

\* Median time from the end of a spoken question to the first full sentence of the answer (text chat, 5 questions).

**Quality after quantization** (`quantization/quality.sh`). Each version is compared with the full-precision model on
held-out cooking text (25,600 tokens of a 1896 cookbook that calibration never saw): how often its most likely next
token is the same as full precision's, and the KL divergence between their next-token probabilities (0 = identical).
Perplexity is on the same cooking text and on WikiText-2 (76,800 tokens); lower is better.

| Version | File size | Same top token | KL divergence | Perplexity, cooking | Perplexity, WikiText-2 |
|---|---|---|---|---|---|
| Full precision (BF16) | 8.05 GB | 100% | 0 | 9.96 | 13.55 |
| 8-bit (Q8_0) | 4.28 GB | 99.2% | 0.0005 | 9.98 | 13.59 |
| 4-bit (Q4_K_M) | 2.50 GB | 90.8% | 0.051 | 9.87 | 13.88 |
| 4-bit (Q4_K_M), calibrated | 2.50 GB | **92.7%** | **0.031** | 10.13 | 13.95 |
| 4-bit (Q4_0) | 2.27 GB | 86.3% | 0.097 | 10.56 | 14.25 |
| 4-bit (Q4_0), calibrated | 2.27 GB | **88.0%** | **0.078** | 10.60 | 14.07 |
| 3-bit (Q3_K_M) | 2.08 GB | 84.1% | 0.165 | 11.21 | 16.40 |
| 3-bit (Q3_K_M), calibrated | 2.08 GB | **86.4%** | **0.107** | 10.54 | 14.72 |

- 8-bit is practically lossless; 4-bit keeps the same top token 86–91% of the time.
- Calibrating on cooking text (an importance matrix from 51,200 tokens of the cookbook's first 70%) brings every
  version closer to full precision at the same size and speed: KL divergence drops 39% (Q4_K_M), 20% (Q4_0) and 35%
  (Q3_K_M). It matters most at 3 bits, where WikiText-2 perplexity improves from 16.40 to 14.72.
- Perplexity moves by about ±0.3 between versions that are equally close to full precision (cooking text, 50 chunks),
  so the top-token and KL numbers are the better measure of quantization damage.

### Speech-to-text: Parakeet TDT 0.6B v2

| Version | File size | Speed | Peak RAM | Word error rate (156 clips) |
|---|---|---|---|---|
| Full precision (fp32) | 2.51 GB | 4.7× faster than real time | 2.53 GB | 1.42% |
| **int8** | **661 MB** | **13× faster than real time** | **1.08 GB** | **1.42%** |

Word error rate is measured on the spoken test set: 26 cooking questions and commands in six synthetic English voices
(US, UK, Australian, Irish, Indian, South African; `bench/make_voice_set.sh`).

### Vision: SmolVLM2

| Model | Runs on | Correct (8 questions) | Time per look | Memory (RAM + GPU) |
|---|---|---|---|---|
| **500M** | **GPU** | **7/8** | **2.95 s** | 0.33 + 0.99 GB |
| 500M | CPU | 7/8 | 5.84 s | 1.08 GB |
| 2.2B | GPU | 8/8 | 37.0 s | 1.77 + 2.48 GB |

### Text-to-speech: Piper (en_US-lessac-medium)

| Version | Time for 4 s of speech |
|---|---|
| **fp32** | **0.58 s** |
| int8 | 0.98 s (slower on this CPU, so the voice stays fp32) |

### Whole assistant: does quantization change what the brain decides?

The spoken test session (26 turns × 6 voices = 156 turns) replayed through the whole assistant (`main.py --replay`,
scored by `bench/score_turns.py`) with each brain version. A turn is right when the assistant does what it should:
start a recipe, run a command, answer, or look through the camera. 84 of the turns reach the brain (the rest are
commands); 48 should be answered and 36 need a look. These runs used a Mac with the same model files, since decisions
don't depend on the hardware.

| Brain | Right action (all 156 turns) | Right decision by the brain (84 turns) |
|---|---|---|
| Full precision (BF16) | 154 | 84 (100%) |
| 8-bit (Q8_0) | 154 | 84 (100%) |
| 4-bit (Q4_K_M) | 154 | 84 (100%) |
| 4-bit (Q4_0) | 154 | 84 (100%) |
| **4-bit (Q4_0), calibrated** | **154** | **84 (100%)** |
| 3-bit (Q3_K_M) | 147 | 77 (92%) |
| 3-bit (Q3_K_M), calibrated | 151 | 81 (96%) |

- Down to 4 bits the brain decides exactly like full precision. Every version misses the same 2 turns, one-word
  commands misheard in one voice ("Go back" → "Goodbye", "Done" → "John"); the brain replied harmlessly ("Enjoy your
  scrambled eggs!").
- At 3 bits the brain starts answering questions about the pot without looking ("Is there enough water in the pot?").
  Calibration on cooking text cuts those mistakes from 7 to 3.
- **The default brain is the calibrated Q4_0**: the fastest format on this CPU, closer to full precision than plain Q4_0,
  and no decision errors.

## Limitations

- The spoken test set uses synthetic voices, which are cleaner than a person talking in a kitchen.
- The vision test set is small (4 photos, 8 questions).
- The camera has fixed focus (sharp beyond about 1–2 m), so it has to be mounted well above the stove.
- The cook can't interrupt a long answer.
- LLM-written recipes are plausible but not checked.

## Repo layout

| Path | What |
|---|---|
| `assistant/` | The assistant: `main.py` (voice loop), `brain.py`, `listen.py`, `stt.py`, `tts.py`, `vision.py`, `camera.py`, `chat.py` (text chat), `recipes.json` |
| `quantization/` | `quantize.sh` (on the board), `quality.sh` (calibration + quality) |
| `bench/` | Benchmarks for each part, the spoken test set generator, the session scorer, memory |
| `setup/` | Board setup and model downloads |
| `data/voice/` | The spoken test session (`utterances.tsv` + WAVs) |
| `results/` | Measurements and logs |
