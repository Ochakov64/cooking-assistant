"""Vision model on POPE (Li et al., EMNLP 2023): does it say an object is in a photo when it isn't?
9,000 yes/no questions "Is there a <object> in the image?" on 500 COCO val2014 photos, half of them yes. Three sets of
3,000 differ only in the "no" objects: random, popular (the most frequent objects in COCO) and adversarial (objects
that often appear together with what is in the photo). Copy used: lmms-lab-encoder/POPE on Hugging Face, revision
4db1276 (sha256-checked against Hugging Face's). Each distinct photo + question is asked once (the "yes" questions are
the same in all three sets), with the assistant's request (vision.ask) and "Answer yes or no.", greedy.
An answer counts by its first word, yes or no; anything else counts as wrong.
usage: (a vision model served on :8081)
  uv run -q --no-project --python 3.12 --with pyarrow python bench/bench_pope.py TAG
  pyarrow is only needed the first time, which unpacks the parquet files into data/pope/
results: results/logs/pope.csv (every answer), results/logs/pope.log (scores per set)
"""
import csv
import datetime
import glob
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, f"{ROOT}/assistant")
import vision

DATA = f"{ROOT}/data/pope"
REV = "4db1276663dfa5eb8ad16a52d24c31a09e470896"
SHA256 = {"test-00000-of-00003.parquet": "38851606d0e9f473c69dd45e3b018286842070473f168f7fa1c82e4c5086f116",
          "test-00001-of-00003.parquet": "6800d7e0d43c7f7eb3e560faee8dd247ac35003f2d43955a29f66ef0dfb2aaa2",
          "test-00002-of-00003.parquet": "f973337fbd2d114aaeeb9b96499b554df17d46654be3ff25aa14d3282c2a9d9a"}


def questions():
    """The 9,000 questions; the first call downloads and unpacks the dataset (photos to data/pope/images/)."""
    path = f"{DATA}/pope.jsonl"
    if not os.path.exists(path):
        import hashlib
        import urllib.request
        import pyarrow.parquet as pq
        os.makedirs(f"{DATA}/images", exist_ok=True)
        rows = []
        for name, sha in SHA256.items():
            file = f"{DATA}/{name}"
            if not os.path.exists(file):
                urllib.request.urlretrieve(
                    f"https://huggingface.co/datasets/lmms-lab-encoder/POPE/resolve/{REV}/data/{name}", file)
            assert hashlib.sha256(open(file, "rb").read()).hexdigest() == sha, f"{file}: checksum differs"
            for r in pq.read_table(file).to_pylist():
                image = f"{DATA}/images/{r['image_source']}.jpg"
                if not os.path.exists(image):
                    open(image, "wb").write(r["image"]["bytes"])
                rows.append({k: r[k] for k in ("question_id", "question", "answer", "image_source", "category")})
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return [json.loads(line) for line in open(path)]


def yes_no(answer):
    word = re.match(r"\W*(\w+)", answer.lower())
    return word.group(1) if word and word.group(1) in ("yes", "no") else None


def scores(qs, said):
    """POPE's measures for one set; 'yes' is the positive class."""
    tp = sum(said[q["image_source"], q["question"]] == "yes" for q in qs if q["answer"] == "yes")
    fp = sum(said[q["image_source"], q["question"]] == "yes" for q in qs if q["answer"] == "no")
    tn = sum(said[q["image_source"], q["question"]] == "no" for q in qs if q["answer"] == "no")
    yes = sum(said[q["image_source"], q["question"]] == "yes" for q in qs)
    precision, recall = tp / max(tp + fp, 1), tp / max(sum(q["answer"] == "yes" for q in qs), 1)
    return {"accuracy": (tp + tn) / len(qs), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9), "yes_ratio": yes / len(qs),
            "unclear": sum(said[q["image_source"], q["question"]] is None for q in qs)}


if __name__ == "__main__":
    assert [yes_no(a) for a in ("Yes.", "no, there isn't", "  NO", "There is a dog.", "")] == ["yes", "no", "no", None, None]
    demo = [{"image_source": "a", "question": "q1", "answer": "yes"}, {"image_source": "a", "question": "q2", "answer": "no"}]
    assert scores(demo, {("a", "q1"): "yes", ("a", "q2"): "yes"}) == \
        {"accuracy": 0.5, "precision": 0.5, "recall": 1.0, "f1": 2 / 3, "yes_ratio": 1.0, "unclear": 0}
    tag, qs = sys.argv[1], questions()
    assert len(qs) == 9000, len(qs)
    pairs = {(q["image_source"], q["question"]): q["answer"] for q in qs}
    assert all(pairs[q["image_source"], q["question"]] == q["answer"] for q in qs)  # same question, same truth
    out = open(f"{ROOT}/results/logs/pope.csv", "a", newline="")
    writer = csv.writer(out)
    if out.tell() == 0:
        writer.writerow(["when", "tag", "image", "question", "expected", "answer"])
    said = {}
    for i, ((image, question), expected) in enumerate(sorted(pairs.items())):
        answer = vision.ask(question, open(f"{DATA}/images/{image}.jpg", "rb").read(), max_tokens=4,
                            suffix=" Answer yes or no.")[0]
        said[image, question] = yes_no(answer)
        writer.writerow([f"{datetime.datetime.now():%F %T}", tag, image, question, expected, answer])
        if i % 500 == 0:
            print(f"{tag}: {i}/{len(pairs)}", flush=True)
    with open(f"{ROOT}/results/logs/pope.log", "a") as log:
        for category in ("random", "popular", "adversarial"):
            s = scores([q for q in qs if q["category"] == category], said)
            line = (f"{tag} {category}: accuracy {100 * s['accuracy']:.1f}%, precision {100 * s['precision']:.1f}%, "
                    f"recall {100 * s['recall']:.1f}%, F1 {100 * s['f1']:.1f}%, said yes {100 * s['yes_ratio']:.1f}%, "
                    f"unclear {s['unclear']}")
            print(line)
            log.write(f"{datetime.datetime.now():%F %T} {line}\n")
