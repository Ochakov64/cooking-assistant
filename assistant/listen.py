"""Hands-free listening: the headset mic streams into Silero VAD (voice activity detection), which cuts out each
thing the cook says as soon as they pause.

usage (check): .venv/bin/python assistant/listen.py models/vad/silero_vad.onnx SOME_SPEECH.wav
"""
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import sherpa_onnx

RATE = 16000


def load_vad(model, silence_s):
    """silence_s: how long a pause ends what the cook is saying. Shorter answers sooner but cuts slow talkers off."""
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = model
    config.silero_vad.min_silence_duration = silence_s
    config.sample_rate = RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)


def utterances(vad, chunks, tick_s=None):
    """Yields each speech segment (float32 samples) as soon as the VAD hears it end. With tick_s, also yields None
    that often, so the caller gets a chance to do something (say a cooking timer) while nobody is talking."""
    window, buf, last_tick = vad.config.silero_vad.window_size, np.zeros(0, np.float32), time.monotonic()
    for chunk in chunks:
        if tick_s and time.monotonic() - last_tick >= tick_s:
            last_tick = time.monotonic()
            yield None
        buf = np.concatenate([buf, chunk])
        while len(buf) >= window:
            vad.accept_waveform(buf[:window])
            buf = buf[window:]
            while not vad.empty():
                samples = np.array(vad.front.samples, np.float32)
                vad.pop()
                yield samples


class Mic:
    """arecord runs in a thread, so audio that arrives while the assistant is busy can be dropped instead of
    piling up and being heard late."""

    def __init__(self, device, on_audio=None):
        """on_audio(chunk) gets every chunk, also the ones dropped while the assistant is busy."""
        cmd = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self.queue, self.listening, self.on_audio = queue.Queue(), True, on_audio
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        while data := self.proc.stdout.read(1024):  # 512 samples = 32 ms
            chunk = np.frombuffer(data, np.int16).astype(np.float32) / 32768
            if self.on_audio:
                self.on_audio(chunk)
            if self.listening:
                self.queue.put(chunk)
        self.queue.put(None)  # arecord stopped (device unplugged or wrong name)

    def chunks(self):
        while (chunk := self.queue.get()) is not None:
            yield chunk
        raise RuntimeError(f"the mic stopped; check the device with `arecord -L` (arecord exit {self.proc.wait()})")

    def turns(self, vad, tick_s=None):
        """Yields what the cook says. The mic is muted while the caller handles it (the assistant is thinking or
        talking), then anything heard meanwhile is thrown away. With tick_s, also yields None that often while
        nobody talks; a caller that speaks then sets listening = False first, and the mic is reset after."""
        # no barge-in, the cook can't interrupt a long answer. Add it if answers get long.
        for samples in utterances(vad, self.chunks(), tick_s):
            if samples is not None:
                self.listening = False
            yield samples
            if not self.listening:
                self.resume(vad)

    def resume(self, vad):
        with self.queue.mutex:
            self.queue.queue.clear()
        vad.reset()
        self.listening = True


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import stt
    vad = load_vad(sys.argv[1], 0.4)
    rate, speech = stt.read_wav(sys.argv[2])
    assert rate == RATE
    quiet = np.zeros(RATE, np.float32)
    clip = np.concatenate([quiet, speech, quiet, speech, quiet])  # two utterances with a 1 s pause between
    found = list(utterances(vad, np.array_split(clip, 97)))  # odd chunk sizes, as a pipe delivers them
    assert len(found) == 2, f"expected 2 utterances, got {len(found)}"
    assert all(abs(len(f) - len(speech)) < 0.6 * RATE for f in found), [len(f) / RATE for f in found]
    print(f"listen self-check ok: 2 utterances of {[round(len(f) / RATE, 2) for f in found]} s "
          f"(speech is {len(speech) / RATE:.2f} s)")
