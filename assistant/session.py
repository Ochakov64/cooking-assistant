"""main.py --save DIR: keeps a cooking session for a demo video filmed without a speaker.

    DIR/mic.wav       everything the mic heard, also while the assistant was talking
    DIR/voice.wav     the assistant's voice on the same timeline as mic.wav (silence in between)
    DIR/voice/*.wav   each sentence on its own, named by when it starts on that timeline (0012.34s.wav)
    DIR/voice.srt     the sentences as subtitles, same timeline
    DIR/looks/        each camera frame the vision model described (0042.10s.jpg) and what it said (0042.10s.txt)

In the video editor, sync mic.wav to the camera's sound (most editors can match clips by waveform), then put
voice.wav and voice.srt at the same start. The timeline is the mic's own sample count (plus the time since its
last chunk arrived), so it stays in step with mic.wav however long the session runs.

usage (check): .venv/bin/python assistant/session.py
"""
import os
import time

import numpy as np

import tts

RATE = 16000  # the mic's


class Session:
    def __init__(self, folder):
        self.folder, self.mic, self.clips = folder, [], []
        self.clock, self.end = (0, None), 0.0  # (mic samples so far, when the last chunk arrived); last sentence's end
        os.makedirs(f"{folder}/voice", exist_ok=True)

    def heard(self, chunk):
        """Every chunk the mic delivers, in order (from the mic's thread)."""
        self.mic.append(chunk)
        self.clock = (self.clock[0] + len(chunk), time.perf_counter())  # one assignment: said() never sees half of it

    def now(self):
        """Seconds into mic.wav. The mic delivers in bursts, so the time since the last one counts too."""
        samples, arrived = self.clock
        return samples / RATE + (time.perf_counter() - arrived if arrived else 0.0)

    def said(self, sentence, rate, samples):
        """A sentence starts playing now."""
        start = max(self.now(), self.end)  # never on top of the end of the sentence before it
        self.end = start + len(samples) / rate
        self.clips.append((start, sentence, rate, samples))
        tts.write_wav(f"{self.folder}/voice/{start:07.2f}s.wav", rate, samples)

    def looked(self, jpeg, description):
        """A camera frame the vision model just described."""
        os.makedirs(f"{self.folder}/looks", exist_ok=True)
        name = f"{self.folder}/looks/{self.now():07.2f}s"
        with open(name + ".jpg", "wb") as f:
            f.write(jpeg)
        with open(name + ".txt", "w") as f:
            f.write(description + "\n")

    def save(self):
        mic = np.concatenate(self.mic) if self.mic else np.zeros(0, np.float32)
        tts.write_wav(f"{self.folder}/mic.wav", RATE, mic)
        if not self.clips:
            return
        rate = self.clips[0][2]
        assert all(r == rate for _, _, r, _ in self.clips), "one voice, one sample rate"
        end = max([len(mic) / RATE] + [start + len(s) / rate for start, _, _, s in self.clips])
        voice = np.zeros(int(end * rate) + 1, np.float32)
        for start, _, _, s in self.clips:
            i = int(start * rate)
            voice[i:i + len(s)] = s
        tts.write_wav(f"{self.folder}/voice.wav", rate, voice)
        with open(f"{self.folder}/voice.srt", "w") as f:
            for n, (start, sentence, _, s) in enumerate(self.clips, 1):
                f.write(f"{n}\n{stamp(start)} --> {stamp(start + len(s) / rate)}\n{sentence}\n\n")


def stamp(seconds):
    """SRT time: 00:01:02,345"""
    m, s = divmod(seconds, 60)
    return f"{int(m // 60):02d}:{int(m % 60):02d}:{s:06.3f}".replace(".", ",")


if __name__ == "__main__":
    import tempfile
    import wave
    folder = tempfile.mkdtemp()
    session = Session(folder)
    session.heard(np.zeros(2 * RATE, np.float32))  # 2 s of mic
    session.said("Hi.", 100, np.ones(50, np.float32))  # starts at 2.0 s and lasts 0.5 s
    session.said("Bye.", 100, -np.ones(30, np.float32))  # comes right after: starts when "Hi." ends, at 2.5 s
    session.heard(np.zeros(RATE, np.float32))  # 3 s in all
    session.save()
    w = wave.open(f"{folder}/voice.wav")
    voice = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    assert w.getframerate() == 100 and len(voice) == 301, (w.getframerate(), len(voice))
    assert voice[199] == 0 and voice[200] > 0 and voice[249] > 0 and voice[250] < 0 and voice[279] < 0
    assert voice[280] == 0
    assert open(f"{folder}/voice.srt").read() == ("1\n00:00:02,000 --> 00:00:02,500\nHi.\n\n"
                                                 "2\n00:00:02,500 --> 00:00:02,800\nBye.\n\n")
    assert os.path.exists(f"{folder}/voice/0002.00s.wav") and wave.open(f"{folder}/mic.wav").getnframes() == 3 * RATE
    assert stamp(3725.5) == "01:02:05,500"
    session.looked(b"jpeg", "An egg.")
    assert [open(f"{folder}/looks/{f}").read() for f in sorted(os.listdir(f"{folder}/looks"))][1] == "An egg.\n"
    print("session self-check ok")
