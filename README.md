# Personal Cooking Assistant

A hands-free cooking assistant that runs entirely on a **Rubik Pi 3** (Qualcomm QCS6490), with no cloud. You talk
to it through a headset while you cook. It reads the recipe step by step, answers questions, works extra ingredients
you have into the recipe, keeps cooking timers, and when a question needs eyes ("are my eggs done?") it decides by
itself to look through the camera.

EC590D course project.

## How it works

![Block diagram](docs/block_diagram.png)

1. **Listening.** The mic streams into Silero VAD, which passes on each question once the cook has been quiet for
   0.4 s. Parakeet turns it into text. Speech much quieter than the cook's (a TV, people in the background) is ignored
   (`--min-level`).
2. **Commands skip the LLM.** "Next", "go back", "repeat", "ingredients", "let's make pancakes" and cooking timers
   ("set a timer for 2 minutes", "how long is left on the timer?", "cancel the timer") are matched directly; the voice
   starts about 1.3 s after the cook stops talking. A timer that runs out is announced even while the assistant is
   only waiting for the cook.
3. **The brain decides.** Everything else goes to Qwen3-4B. A llama.cpp grammar forces its reply to start with one of
   three heads:
   - `SAY:` an answer, spoken as soon as each sentence is complete;
   - `LOOK:` the question needs the camera. "Let me take a look" is spoken the moment the brain decides to look. The
     vision model describes the newest frame in one sentence, and the cook hears that description followed by the
     current step ("The camera sees: … This step: …");
   - `RECIPE:` a dish to start. A dish with no saved recipe gets one written by the LLM (JSON-schema constrained),
     using the ingredients the cook said they have, and saved to the recipe book.
4. **Adding ingredients.** Mid-recipe, "I also have tomatoes, jalapeños and cheese" makes the LLM work them into the
   remaining steps as new steps (JSON-schema constrained, with one worked example in the prompt). The recipe book
   isn't changed.
5. **Speaking.** The first piece of an answer is spoken from its first comma (once it has 4 words), the rest sentence
   by sentence; Piper synthesizes piece N+1 while piece N plays. The text appears on screen when its voice starts.

Why the camera answer is a description: on the cook's stove, the vision models answered yes/no questions about a whole
egg in a pan (cracked? stove on? oil? still in its shell?) right 2 of 4 times, while their descriptions were right.
Given a correct description at step 4, Qwen3-4B still answered with the step's own words ("the egg white is set, but
the yolk is still runny"), at full precision too, so the cook gets the description and the step and judges.

## Hardware

| Part | What |
|---|---|
| Board | Rubik Pi 3: Qualcomm QCS6490, 4× Cortex-A78 + 4× Cortex-A55, Adreno 643 GPU, 8 GB RAM (7.1 GB usable), Ubuntu 24.04 |
| Camera | Raspberry Pi Camera Module 3 on CAM1 (22-pin to 15-pin cable), through Qualcomm's `qtiqmmfsrc` GStreamer source, at 14 fps (the only rate the camera stack offers). Fixed focus: this board has no driver for its focus motor |
| Mic | Apple EarPods (USB-C), a USB audio device |
| Voice output | The board's 3.5 mm jack passes no audio with this Ubuntu image, in either direction (`aplay`/`arecord` fail with EINVAL; the kernel's audio DAI uses placeholder ops), and HDMI audio is off. Answers are shown as text; for a filmed demo the voice is saved and added to the video afterwards (`--speaker silent --save`). Any working ALSA output (a USB or Bluetooth speaker) can be passed as `--speaker` |

The board's Hexagon NPU isn't supported by llama.cpp, so the brain runs on the four fast A78 cores and the vision model
on the GPU.

## Setup (on the board)

```bash
git clone <this repo> ~/Desktop/590D && cd ~/Desktop/590D
setup/install.sh            # llama.cpp (Snapdragon build, pinned), Python env, GStreamer bindings
setup/download_models.sh    # speech detection, Parakeet, Piper, VisionPsy2, SmolVLM2, full-precision Qwen3-4B
quantization/quantize.sh    # Qwen3-4B -> 8-bit, 4-bit and calibrated 4-bit; Parakeet -> int8; all on the board
assistant/start.sh          # starts the brain and vision servers, then the assistant
```

- **Filmed demo:** `assistant/demo.sh`. The board's button (40-pin header pin 15) starts and ends each take; if the
  SDP rig's recorder is installed, which uses the same button, it's paused until the next reboot. A take is saved in
  `~/demo/take-<date-time>`: `mic.wav` (everything the mic heard), `voice.wav` (the assistant's voice on the
  same timeline), one WAV per sentence and `voice.srt` (subtitles). Sync `mic.wav` to the camera's sound in the video
  editor; `voice.wav` then lines up with it (`assistant/session.py`).
- **Voice only (no camera):** `assistant/start.sh --no-camera`.
- **Text chat (type or record a question, read the answer):** `assistant/chat.py`.
- **Other headset devices:** `--mic` and `--speaker` take any ALSA device (see `arecord -L` / `aplay -L`).
- **Another brain:** `BRAIN=models/llm/Qwen3-4B-Q8_0.gguf assistant/start.sh`.
- **Calibration:** the calibrated 4-bit brain uses `quantization/imatrix-cooking.gguf`, an importance matrix made by
  `quantization/quality.sh` from the full-precision model reading cooking text. That step needs more RAM than the board
  has (it ran on a Mac), so the matrix is committed; the quantization itself runs on the board.
- **Vision model from its original weights:** `quantization/quantize_vlm.sh` (on a Mac; it needs PyTorch) converts
  VisionPsy2-850M's original BF16 weights with llama.cpp's converter and quantizes them to 8-bit and 4-bit. Its 8-bit
  version matches the published one: 308 of 320 tensors are byte-identical, and the two gave the same text on 15 test
  inputs.

## On-device techniques

| Technique | Where | What it buys |
|---|---|---|
| **4-bit quantization** of the brain (llama.cpp Q4_0 / Q4_K_M) | `quantization/quantize.sh` | The full model (8.05 GB) doesn't fit in RAM; 4-bit is 2.27 GB and generates 1.9× faster than 8-bit |
| **Calibrated quantization** (importance matrix from cooking text) | `quantization/quality.sh` | 20–39% lower KL divergence from the full model at the same size |
| **int8 quantization** of speech-to-text (ONNX Runtime dynamic) | `quantization/quantize.sh` | 2.8× faster, 2.3× less RAM, same word error rate |
| **Dynamic inference:** the LLM decides when to run the vision model; commands skip the LLM | `assistant/brain.py` | The vision model only runs for questions that need it; commands answer in under 1 s |
| **KV-cache prefill** of the recipe prompt while step 1 is read aloud | `Brain.warm_up` | A question only pays for its own tokens: first token in ~2 s instead of ~10 s |
| **Streaming:** sentence-by-sentence speech, synthesis overlapped with playback | `brain.sentences`, `tts.speak` | The voice starts after the first sentence, not the whole answer |
| **Hardware mapping:** brain pinned to the A78 cores, vision model on the Adreno GPU | `assistant/serve.sh`, `start.sh` | The two models don't compete for the same cores |

### How the calibration works

1. The full-precision Qwen3-4B reads 51,200 tokens (100 chunks of 512) of *The Boston Cooking-School Cook Book*
   (Fannie Farmer, 1896, Project Gutenberg #65061), the first 70% of the book. llama.cpp's `llama-imatrix` records how
   strongly each input of every weight matrix is used: which weights matter most for cooking text.
2. `llama-quantize Q4_0 --pure --imatrix` rounds each block of 32 weights to 4 bits, choosing the block's scale so the
   rounding error is smallest on those important weights. The format and file size don't change.
3. The last 30% of the book, which calibration never sees, is the test text for perplexity and KL divergence.

## Making it faster

Measured on the board with the default brain (calibrated 4-bit) and the spoken test session in two voices (52 turns,
nothing played). Times are seconds after the cook stops talking: median (95th percentile). The "before" numbers are
from the 2026-12-04 run (brain context 4096 tokens), the "after" numbers from 2026-12-06 (2048).

| Change | Where | Measured effect |
|---|---|---|
| 4-bit brain instead of 8-bit | `quantization/quantize.sh` | 6.6 vs 3.5 tokens/s; the 8-bit brain was killed for lack of memory next to the speech and vision models |
| int8 speech-to-text | `quantization/quantize.sh` | 13× vs 4.7× faster than real time |
| Commands and timers skip the LLM | `Brain.handle` | voice starts 1.27 s (1.71), against 5.50 s (6.28) for an LLM answer |
| Recipe prompt prefilled into the KV cache while step 1 is read | `Brain.warm_up` | first token ~2 s instead of ~10 s |
| Streaming: pieces spoken as they are written, synthesis overlapped with playback | `brain.sentences`, `tts.speak` | after the first piece, each next piece is ready before the previous one ends |
| "Let me take a look" spoken as soon as the brain decides to look | `Brain.ask_llm` | voice starts 3.06 s (5.15) on camera questions |
| The voice starts at the first comma of an answer | `brain.sentences` | answers: voice starts 5.95 → **5.50 s** (7.17 → 6.28) |
| Brain context 2048 tokens instead of 4096 | `assistant/start.sh` | brain peak RAM 4732 → 4480 MB; with 4096 the brain was killed for lack of memory once the camera service was running |
| Models stay loaded between demo takes | `assistant/serve.sh` | a take started listening 5 s after the button press (one test); without it, each take reloads both models first |

Right actions stayed 52/52 before and after.

## Results

All speed and memory numbers are measured on the Rubik Pi 3 (4 threads on the A78 cores unless noted). Quality numbers
(perplexity, word error rate, answer accuracy) don't depend on the hardware and were measured with the same model files
on a Mac. Details and raw logs: [results/quantization.md](results/quantization.md),
[results/first_measurements.md](results/first_measurements.md), [results/logs/](results/logs/).

### Brain: Qwen3-4B

| Version | File size | Generation | Prompt reading | Answer starts* |
|---|---|---|---|---|
| Full precision (BF16) | 8.05 GB | doesn't fit in 7.1 GB RAM | | |
| 8-bit (Q8_0) | 4.28 GB | 3.5 tokens/s | 21 tokens/s | 7.9 s |
| 4-bit (Q4_K_M) | 2.50 GB | 6.0 tokens/s | 25 tokens/s | 4.8 s |
| **4-bit (Q4_0)** | **2.27 GB** | **6.6 tokens/s** | 34 tokens/s | **4.0 s** |
| 4-bit (Q4_0), Adreno GPU | 2.27 GB | 5.9 tokens/s | 50 tokens/s | 5.1 s |

\* Median time from the end of a spoken question to the first full sentence of the answer (text chat, 5 questions).

**Quality after quantization.** Each version is compared with the full-precision model on held-out cooking text
(25,600 tokens of the cookbook that calibration never saw): how often its most likely next token is the same as full
precision's, and the KL divergence between their next-token probabilities (0 = identical). Perplexity is on the same
cooking text and on WikiText-2 (76,800 tokens); lower is better.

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
- Calibrating on cooking text brings every version closer to full precision at the same size: KL divergence drops 39%
  (Q4_K_M), 20% (Q4_0) and 35% (Q3_K_M). It matters most at 3 bits, where WikiText-2 perplexity improves from 16.40 to
  14.72.
- Perplexity moves by about ±0.3 between versions that are equally close to full precision (cooking text, 50 chunks),
  so the top-token and KL numbers are the better measure of quantization damage.

### Speech-to-text: Parakeet TDT 0.6B v2

| Version | File size | Speed | Peak RAM | Word error rate (156 clips) |
|---|---|---|---|---|
| Full precision (fp32) | 2.51 GB | 4.7× faster than real time | 2.53 GB | 1.42% |
| **int8** | **661 MB** | **13× faster than real time** | **1.08 GB** | **1.42%** |

Word error rate is measured on a spoken test set: 26 cooking questions and commands in six synthetic English voices
(US, UK, Australian, Irish, Indian, South African).

### Vision: VisionPsy2-850M (SmolVLM2-500M before 2026-12-06)

| Model | Runs on | Correct (8 questions) | Time per look | Memory (RAM + GPU) |
|---|---|---|---|---|
| **VisionPsy2-850M** (8-bit) | **GPU** | **8/8** | **2.43 s** | 0.71 + 1.41 GB |
| SmolVLM2-500M | GPU | 7/8 | 2.95 s | 0.33 + 0.99 GB |
| SmolVLM2-500M | CPU | 7/8 | 5.84 s | 1.08 GB |
| SmolVLM2-2.2B | GPU | 8/8 | 37.0 s | 1.77 + 2.48 GB |

The 8 questions are about 4 Wikimedia Commons photos (asparagus steaming, a fried egg, potato pancakes, spaghetti
cooking).

On the cook's own stove (camera frames from 2026-12-06):

| Scene | SmolVLM2-500M | VisionPsy2-850M |
|---|---|---|
| Empty stovetop | "The pan or pot contains a dark liquid, possibly oil…" | "There is no pan or pot visible in this image; it shows a black glass stovetop surface…" |
| Whole egg in its shell, dry pan | "an egg… brown and has a small hole in the center" | "An egg, light brown and oval, is centered in the brown pan." |
| Raw yolk in one bowl, fried egg in another | n/a | "Top bowl: yellow egg yolk; bottom bowl: scrambled egg with some cooked egg white and browned bits." |

**POPE: does it say something is there when it isn't?** POPE (Li et al., EMNLP 2023) asks 9,000 yes/no questions,
"Is there a {object} in the image?", about 500 COCO val2014 photos; half the answers are yes. Its three sets of 3,000
differ only in the absent objects: random, popular (the most frequent objects in COCO) and adversarial (objects that
often appear together with what is in the photo, like a backpack in a snowboarding photo). Each of the 5,170 distinct
photo + question pairs was asked once, with the assistant's own request and "Answer yes or no.", greedy, on a Mac with
the same 8-bit model files and server settings as on the board.

| Set | Model | Accuracy | Precision | Recall | F1 | Said "yes" |
|---|---|---|---|---|---|---|
| Random | **VisionPsy2-850M** | **91.1%** | **97.5%** | 84.3% | **90.4%** | 43.2% |
| Random | SmolVLM2-500M | 86.7% | 85.1% | 89.0% | 87.0% | 52.3% |
| Popular | **VisionPsy2-850M** | **88.2%** | **91.5%** | 84.3% | **87.7%** | 46.1% |
| Popular | SmolVLM2-500M | 80.4% | 75.9% | 89.0% | 82.0% | 58.6% |
| Adversarial | **VisionPsy2-850M** | **86.2%** | **87.7%** | 84.3% | **86.0%** | 48.0% |
| Adversarial | SmolVLM2-500M | 75.1% | 69.6% | 89.0% | 78.1% | 63.9% |

- Absent objects answered "yes" (of 1,500 per set): VisionPsy2 32 / 118 / 177, SmolVLM2 233 / 423 / 583 (random /
  popular / adversarial). Present objects answered "no": VisionPsy2 236, SmolVLM2 165, the same in every set.
- SmolVLM2 says "yes" too often (up to 64% where 50% is right), which is the mistake it made on the empty stovetop.

### Text-to-speech: Piper (en_US-lessac-medium)

| Version | Time for 4 s of speech |
|---|---|
| **fp32** | **0.58 s** |
| int8 | 0.98 s (slower on this CPU, so the voice stays fp32) |

### Whole assistant: does quantization change what the brain decides?

The spoken test session (26 turns × 6 voices = 156 turns) replayed through the whole assistant with each brain
version. A turn is right when the assistant does what it should: start a recipe, run a command, answer, or look
through the camera. 84 of the turns reach the brain (the rest are commands); 48 should be answered and 36 need a look.
These runs used a Mac with the same model files, since decisions don't depend on the hardware.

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

### Whole assistant on the board: speed and memory

The spoken test session in two voices (Samantha, Rishi: 52 turns) replayed on the board through the whole assistant,
with the vision model on the GPU and nothing played. Seconds after the cook stops talking: median / 95th percentile.
Peak RAM is the brain server's VmHWM (it counts the memory-mapped model file).

| Brain | Right action | Command: voice starts | Answer: voice starts | Look: voice starts | Brain peak RAM |
|---|---|---|---|---|---|
| 8-bit (Q8_0) | killed for lack of memory at the start of the first voice (4.8 GB anonymous memory) | | | | |
| 4-bit (Q4_K_M) | 52/52 | 1.33 / 1.72 | 7.71 / 11.03 | 3.77 / 7.89 | 4853 MB |
| 4-bit (Q4_0) | 52/52 | 1.26 / 1.62 | 5.14 / 7.19 | 2.94 / 5.17 | 4769 MB |
| 4-bit (Q4_0), calibrated | 52/52 | 1.26 / 1.64 | 5.95 / 7.17 | 3.00 / 5.21 | 4732 MB |
| **calibrated, with the speed-ups above** | **52/52** | **1.27 / 1.71** | **5.50 / 6.28** | **3.06 / 5.15** | **4480 MB** |

- The vision model's description of a frame (VisionPsy2-850M) took 3.65 s per look (median of 12) in a replay on
  2026-12-06, and 4.63 s (median of 26) in live demo takes, where it includes grabbing the camera frame.
- The other parts, measured in the last run above (with SmolVLM2-500M as the vision model): the vision model 315 MB
  RAM + 1033 MB GPU memory; the assistant program (speech detection, speech-to-text, text-to-speech) 1236–1240 MB
  peak. With both models loaded and the assistant program not running, 1872 MB of the board's 7284 MB was available.
  GPU memory comes out of the same RAM.

### Answer accuracy: MMLU Nutrition

The benchmark's 306 four-choice test questions on food and nutrition (Hendrycks et al., ICLR 2021, MIT license), in
its original 5-shot format, greedy decoding, the reply held to one letter. Run on a Mac with the same model files. With
306 questions a score is ±5 points at 95% confidence, so the scores don't separate the versions; the number of answers
that change from full precision does.

| Version | Right | Same answer as full precision |
|---|---|---|
| Full precision (BF16) | 225 (73.5%) | 306 |
| 8-bit (Q8_0) | 225 (73.5%) | 302 |
| 4-bit (Q4_K_M) | 226 (73.9%) | 282 |
| 4-bit (Q4_K_M), calibrated | 227 (74.2%) | 286 |
| 4-bit (Q4_0) | 223 (72.9%) | 273 |
| **4-bit (Q4_0), calibrated** | **228 (74.5%)** | **276** |
| 3-bit (Q3_K_M) | 220 (71.9%) | 256 |
| 3-bit (Q3_K_M), calibrated | 216 (70.6%) | 268 |

- 8-bit changes 4 of the 306 answers, 4-bit 20–33, 3-bit 38–50.
- Calibration lowers the number of changed answers in every format: Q4_K_M 24 → 20, Q4_0 33 → 30, Q3_K_M 50 → 38.

## Limitations

- The spoken test set uses synthetic voices, which are cleaner than a person talking in a kitchen.
- The vision models can't be trusted with yes/no questions about the pan, so the assistant only describes what it sees
  and the cook judges.
- The camera has fixed focus (sharp beyond about 1–2 m), so it has to be mounted well above the stove.
- The cook can't interrupt a long answer.
- LLM-written recipes and ingredient additions are plausible but not checked. In tests, where the additions landed
  depended on the step the cook was on.
- The 3.5 mm jack passes no audio on this Ubuntu image (see Hardware).

## Repo layout

| Path | What |
|---|---|
| `assistant/` | The assistant: `main.py` (voice loop), `brain.py`, `listen.py`, `stt.py`, `tts.py`, `vision.py`, `camera.py`, `session.py` (saved demo takes), `button.py` + `demo.sh` (demo mode), `console.sh` (filming from the text console), `chat.py` (text chat), `recipes.json` |
| `quantization/` | `quantize.sh` (brain and speech-to-text, on the board), `quality.sh` (calibration + quality), `quantize_vlm.sh` (vision model from its original weights), `imatrix-cooking.gguf` |
| `bench/` | Benchmarks for each part, the spoken test set generator, the session scorer, memory, energy (`power.py`, `energy.sh`), answer accuracy (`bench_accuracy.py`), POPE (`bench_pope.py`) |
| `setup/` | Board setup and model downloads |
| `data/voice/` | The spoken test session (`utterances.tsv` + WAVs in six voices) |
| `results/` | Measurements and logs |
| `docs/` | The block diagram |

## Ai Notice
-Claude (Anthropic) was used as an assistant for debugging my code, understanding open-source code, following coding conventions, and writing this README.

