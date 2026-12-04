"""Scores replayed test sessions (assistant/main.py --replay ... --tag TAG) from results/logs/turns.csv against
data/voice/utterances.tsv: speech-to-text word error rate, how many turns did what they should (start a recipe,
a command, an answer, or a camera look), and the latency of each kind of turn.

usage: .venv/bin/python bench/score_turns.py TAG_PREFIX [TAG_PREFIX ...]   # e.g. Q4_0-cpu/ (all voices of that run)
"""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_stt import normalize, word_errors  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KIND = {"llm": "answer", "look": "look"}  # every other route is a command or recipe start that skips the LLM


def p(values, q):
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1] if len(values) > 1 else values[0]


def score(prefix):
    expected = {r["id"]: r for r in csv.DictReader(open(f"{ROOT}/data/voice/utterances.tsv"), delimiter="\t")}
    rows = [r for r in csv.DictReader(open(f"{ROOT}/results/logs/turns.csv")) if r["tag"].startswith(prefix)]
    if not rows:
        sys.exit(f"no turns tagged {prefix!r}")
    errors = words = right = 0
    times = {}
    for r in rows:
        want = expected[r["input"]]
        ref = normalize(want["text"])
        errors, words = errors + word_errors(ref, normalize(r["heard"])), words + len(ref)
        right += r["route"] == want["route"]
        if r["route"] != want["route"]:
            print(f"  {r['tag']} {r['input']}: {want['text']!r} heard as {r['heard']!r} -> {r['route']}, "
                  f"expected {want['route']}")
        kind = KIND.get(want["route"], "command")
        for key in ["first_audio_s", "total_s"]:
            if r[key]:
                times.setdefault((kind, key), []).append(float(r[key]))
    print(f"{prefix}: {len(rows)} turns, word error rate {errors / words:.1%}, right action {right}/{len(rows)}")
    print("  seconds after the cook stops talking  | voice starts p50 / p95 | answer done p50 / p95")
    for kind in ["command", "answer", "look"]:
        a, d = times.get((kind, "first_audio_s"), []), times.get((kind, "total_s"), [])
        if a:
            print(f"  {kind:8} (n={len(a):3})                      | {p(a, 50):5.2f} / {p(a, 95):5.2f}"
                  f"          | {p(d, 50):5.2f} / {p(d, 95):5.2f}")


if __name__ == "__main__":
    assert p([1.0, 2.0, 3.0], 50) == 2.0 and p([4.0], 95) == 4.0
    for prefix in sys.argv[1:]:
        score(prefix)
