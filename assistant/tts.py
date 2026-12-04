"""Text-to-speech with a Piper voice through sherpa-onnx, played with ALSA's aplay.

usage (benchmark): .venv/bin/python assistant/tts.py MODEL_DIR [--play]
"""
import glob
import subprocess
import sys
import time
import wave

import numpy as np
import sherpa_onnx


def load(model_dir, threads=2):
    """model_dir is a sherpa-onnx vits-piper folder (normal or int8)."""
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=glob.glob(f"{model_dir}/*.onnx")[0], tokens=f"{model_dir}/tokens.txt",
        data_dir=f"{model_dir}/espeak-ng-data")
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=threads)))


def synth(tts, text):
    audio = tts.generate(text)
    return audio.sample_rate, np.asarray(audio.samples, np.float32)


def write_wav(path, rate, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def play(rate, samples, device="default", path="/dev/shm/tts.wav"):
    """Starts playback without blocking; returns the aplay process."""
    write_wav(path, rate, samples)
    return subprocess.Popen(["aplay", "-q", "-D", device, path])


class Silent:
    """Stands in for aplay when nothing is played: wait() returns when the sentence would have finished."""

    def __init__(self, seconds):
        self.end = time.perf_counter() + seconds

    def wait(self):
        time.sleep(max(0.0, self.end - time.perf_counter()))


def speak(tts, sentences, device="default", timing=None, on_start=None):
    """Synthesizes sentence N+1 while sentence N plays, so long answers start talking sooner.
    device "none" only synthesizes (benchmarks); "silent" plays nothing but takes as long as playing would (a demo
    without a speaker). on_start(sentence, rate, samples) runs as each sentence starts playing;
    timing["first_audio"] is when the first one does."""
    player = None
    for i, sentence in enumerate(sentences):
        rate, samples = synth(tts, sentence)
        if player:
            player.wait()
        if device == "silent":
            player = Silent(len(samples) / rate)
        elif device != "none":
            player = play(rate, samples, device, f"/dev/shm/tts{i % 2}.wav")  # 2 files: never overwrite the one playing
        if on_start:
            on_start(sentence, rate, samples)
        if timing is not None:
            timing.setdefault("first_audio", time.perf_counter())
    if player:
        player.wait()


if __name__ == "__main__":
    tts = load(sys.argv[1])
    text = "Add the onions and stir them for about five minutes, until they turn golden."
    synth(tts, "Warm up.")
    t0 = time.perf_counter()
    rate, samples = synth(tts, text)
    dt = time.perf_counter() - t0
    print(f"{dt:.2f}s for {len(samples) / rate:.1f}s of speech, RTF {dt / (len(samples) / rate):.3f}")
    if "--play" in sys.argv:
        speak(tts, ["Okay, let's start.", text])
