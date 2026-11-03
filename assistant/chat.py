"""Text checkpoint: talk to the brain by typing or by voice, read its answers as text. No camera or speech output yet.

Start the brain's LLM first, then the chat (on the Pi, from ~/Desktop/590D):
    assistant/serve.sh 8080 results/logs/llm.log --device none -np 1 -c 4096 --jinja -m models/llm/<model>.gguf
    .venv/bin/python assistant/chat.py [--stt <parakeet model dir>] [--mic <arecord device>]

At the prompt: type a message, or press Enter on an empty line to talk (Enter again to stop),
or give a path to a 16 kHz mono .wav file to transcribe it.
"""
import argparse
import os
import signal
import subprocess
import time

import stt
from brain import Brain

ROOT = os.path.join(os.path.dirname(__file__), "..")


def record(device, path="/dev/shm/mic.wav"):
    rec = subprocess.Popen(["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", "16000", "-c", "1", path])
    input("  listening... press Enter when you're done ")
    rec.send_signal(signal.SIGINT)  # arecord finishes the WAV header on SIGINT
    rec.wait()
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stt", default=f"{ROOT}/models/stt/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
    parser.add_argument("--mic", default="default", help="arecord device, see `arecord -L`")
    args = parser.parse_args()

    recognizer = stt.load(args.stt)
    brain = Brain(camera=False)
    print("Ready. Try: let's make pancakes / I want to cook chicken curry / next / how much salt?")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        t = {"start": time.perf_counter()}
        if not line or line.endswith(".wav"):
            path = record(args.mic) if not line else line
            t["start"] = time.perf_counter()  # latency counts from the end of speech
            line = stt.transcribe(recognizer, *stt.read_wav(path))
            t["stt"] = time.perf_counter()
            print(f"  heard: {line!r}")
            if not line:
                continue
        print("bot> ", end="", flush=True)
        for sentence in brain.handle(line, None, t):
            t.setdefault("first_sentence", time.perf_counter())
            print(sentence, end=" ", flush=True)
        t["end"] = time.perf_counter()
        stages = [f"{name} {t[key] - t['start']:.1f}s" for name, key in
                  [("speech-to-text", "stt"), ("first token", "llm_first_token"),
                   ("first sentence", "first_sentence"), ("total", "end")] if key in t]
        extra = [f"fast path: {t['fast_path']}"] if "fast_path" in t else []
        extra += [f"wrote recipe in {t['write_recipe_s']:.0f}s"] if "write_recipe_s" in t else []
        print(f"\n  [{', '.join(stages + extra)}]")
