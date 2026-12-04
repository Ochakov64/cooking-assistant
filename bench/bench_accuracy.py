"""Accuracy of a brain version on MMLU Nutrition (Hendrycks et al., ICLR 2021, MIT license): the benchmark's 306 test
questions on food and nutrition, four choices each, in its original 5-shot format (the subject's 5 dev questions with
their answers come first; they're the same for every question, so the brain reads them once and keeps them cached).
As in the original, the model continues the text after "Answer:" (no chat template); greedy, held to one letter.
usage: (a brain served on :8080) .venv/bin/python bench/bench_accuracy.py TAG
results: results/logs/accuracy.csv (every answer), results/logs/accuracy.log (scores)
"""
import csv
import datetime
import json
import math
import os
import sys
import urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = f"{ROOT}/data/mmlu"
ROWS = ("https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=nutrition&split={split}"
        "&offset={offset}&length=100")
HEADER = "The following are multiple choice questions (with answers) about nutrition.\n\n"


def split(name):
    """The questions of one split, downloaded from Hugging Face (cais/mmlu) the first time."""
    path = f"{DATA}/nutrition_{name}.jsonl"
    if not os.path.exists(path):
        rows, total = [], 1
        while len(rows) < total:
            with urllib.request.urlopen(ROWS.format(split=name, offset=len(rows))) as response:
                page = json.load(response)
            assert page["rows"], f"no rows from {ROWS.format(split=name, offset=len(rows))}"
            rows += [r["row"] for r in page["rows"]]
            total = page["num_rows_total"]
        os.makedirs(DATA, exist_ok=True)
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return [json.loads(line) for line in open(path)]


def block(q, answered):
    text = q["question"].strip() + "".join(f"\n{letter}. {c}" for letter, c in zip("ABCD", q["choices"])) + "\nAnswer:"
    return text + f" {'ABCD'[q['answer']]}\n\n" if answered else text


def ask(prompt):
    body = {"prompt": prompt, "grammar": 'root ::= " " [ABCD]', "n_predict": 2, "temperature": 0, "cache_prompt": True}
    request = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["content"].strip()


if __name__ == "__main__":
    example = {"question": "Q?\n", "choices": ["w", "x", "y", "z"], "answer": 2}
    assert block(example, True) == "Q?\nA. w\nB. x\nC. y\nD. z\nAnswer: C\n\n"
    tag, shots, test = sys.argv[1], split("dev"), split("test")
    assert len(shots) == 5 and len(test) == 306, (len(shots), len(test))
    prefix = HEADER + "".join(block(q, True) for q in shots)
    out = open(f"{ROOT}/results/logs/accuracy.csv", "a", newline="")
    writer = csv.writer(out)
    if out.tell() == 0:
        writer.writerow(["when", "tag", "question", "expected", "answer"])
    right = 0
    for i, q in enumerate(test):
        answer = ask(prefix + block(q, False))
        right += answer == "ABCD"[q["answer"]]
        writer.writerow([f"{datetime.datetime.now():%F %T}", tag, i, "ABCD"[q["answer"]], answer])
    p = right / len(test)
    line = (f"{tag}: MMLU Nutrition {right}/{len(test)} right ({100 * p:.1f}% ± {196 * math.sqrt(p * (1 - p) / len(test)):.1f}"
            " at 95% confidence)")
    print(line)
    with open(f"{ROOT}/results/logs/accuracy.log", "a") as f:
        f.write(f"{datetime.datetime.now():%F %T} {line}\n")
