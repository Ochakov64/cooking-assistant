"""Speech-to-text benchmark for one Parakeet model folder (int8 or fp16).

Reports load time, real-time factor (processing time / audio length; below 1 is faster than real time),
peak RAM, and word error rate for every WAV that has a same-named .txt reference transcript.

usage: .venv/bin/python bench/bench_stt.py MODEL_DIR WAV [WAV ...]
"""
import os
import re
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "assistant"))
import stt

BIG_CORES = {4, 5, 6, 7}  # Cortex-A78 cores on the QCS6490; 0-3 are the slow A55s


def normalize(text):
    return re.sub(r"[^\w' ]", " ", text.lower()).split()


def word_errors(ref_words, hyp_words):
    """Word-level edit distance: substitutions + insertions + deletions."""
    dist = list(range(len(hyp_words) + 1))
    for i, ref in enumerate(ref_words, 1):
        diag, dist[0] = dist[0], i
        for j, hyp in enumerate(hyp_words, 1):
            diag, dist[j] = dist[j], min(dist[j] + 1, dist[j - 1] + 1, diag + (ref != hyp))
    return dist[-1]


assert word_errors("a b c".split(), "a x c".split()) == 1
assert word_errors("a b c".split(), "a c".split()) == 1
assert word_errors([], "a".split()) == 1

if __name__ == "__main__":
    model_dir, wavs = sys.argv[1], sys.argv[2:]
    if hasattr(os, "sched_setaffinity"):  # Linux (the board); accuracy runs on a Mac skip the pinning
        os.sched_setaffinity(0, BIG_CORES)

    t0 = time.perf_counter()
    recognizer = stt.load(model_dir, threads=len(BIG_CORES))
    load_s = time.perf_counter() - t0

    audio_s = proc_s = errors = ref_words = 0
    for path in wavs:
        rate, samples = stt.read_wav(path)
        t0 = time.perf_counter()
        text = stt.transcribe(recognizer, rate, samples)
        dt = time.perf_counter() - t0
        audio_s += len(samples) / rate
        proc_s += dt
        line = f"{os.path.basename(path)}  {dt:.2f}s  RTF {dt / (len(samples) / rate):.3f}  | {text}"
        ref_path = os.path.splitext(path)[0] + ".txt"
        if os.path.exists(ref_path):
            ref = normalize(open(ref_path).read())
            e = word_errors(ref, normalize(text))
            errors, ref_words = errors + e, ref_words + len(ref)
            line += f"  [WER {e / max(len(ref), 1):.1%}]"
        print(line)

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wer = f"{errors / ref_words:.2%}" if ref_words else "n/a (no .txt references)"
    print(f"\nmodel={os.path.basename(model_dir.rstrip('/'))} load={load_s:.1f}s files={len(wavs)} "
          f"audio={audio_s:.1f}s RTF={proc_s / audio_s:.3f} peak_RAM={peak_mb:.0f}MB WER={wer}")
