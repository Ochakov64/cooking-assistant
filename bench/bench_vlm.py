"""Vision-model benchmark: accuracy, latency and server memory on a labeled kitchen photo set.

Start the model first (pinned to the fast A78 cores), e.g.:
  taskset -c 4-7 llama.cpp/bin/llama-server -t 4 -c 2048 --port 8081 \
      -m models/vlm/SmolVLM2-500M-Video-Instruct-Q8_0.gguf \
      --mmproj models/vlm/mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf
then:
  .venv/bin/python bench/bench_vlm.py data/vlm/questions.jsonl

questions.jsonl has one object per line, image paths relative to the file:
  {"image": "pan_01.jpg", "question": "Is the water boiling?", "expect": ["yes"]}
An answer counts as correct when it contains any of the "expect" words (case-insensitive).
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "assistant"))
import vision


def correct(answer, expect):
    words = set(re.findall(r"[\w']+", answer.lower()))
    return any(e.lower() in words or (" " in e and e.lower() in answer.lower()) for e in expect)


assert correct("Yes, it is boiling.", ["yes"]) and not correct("Not yet.", ["yes"])
assert correct("The onions look golden brown", ["golden brown"])


def server_peak_mem_mb(port):
    """(peak CPU RSS, peak GPU memory) in MB of the llama-server on this port, or None.

    On the Adreno GPU, model weights and KV cache live in GPU-driver (kgsl) allocations that don't show up in
    the process RSS, so the GPU peak is read from kgsl's per-process counter.
    """
    pids = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
    for pid in pids:
        if f"--port\0{port}\0" in open(f"/proc/{pid}/cmdline").read():
            rss = next(int(l.split()[1]) / 1024 for l in open(f"/proc/{pid}/status") if l.startswith("VmHWM"))
            kgsl = f"/sys/class/kgsl/kgsl/proc/{pid}/kernel_max"
            gpu = int(open(kgsl).read()) / 2**20 if os.path.exists(kgsl) else 0
            return rss, gpu
    return None


if __name__ == "__main__":
    qfile = sys.argv[1]
    items = [json.loads(line) for line in open(qfile) if line.strip()]
    base = os.path.dirname(qfile)
    latencies, hits = [], 0
    for item in items:
        jpeg = open(os.path.join(base, item["image"]), "rb").read()
        t0 = time.perf_counter()
        answer, timings = vision.ask(item["question"], jpeg)
        dt = time.perf_counter() - t0
        ok = correct(answer, item["expect"])
        latencies.append(dt)
        hits += ok
        print(f"{'OK ' if ok else 'MISS'} {dt:5.2f}s  prompt {timings.get('prompt_ms', 0) / 1000:.2f}s "
              f"gen {timings.get('predicted_per_second', 0):.1f} tok/s  {item['image']}: {item['question']} -> {answer}")
    mem = server_peak_mem_mb(vision.VLM_URL.rsplit(":", 1)[1])
    mem = f"CPU {mem[0]:.0f}MB + GPU {mem[1]:.0f}MB = {sum(mem):.0f}MB" if mem else "n/a"
    print(f"\nitems={len(items)} accuracy={hits / len(items):.1%} "
          f"latency p50={statistics.median(latencies):.2f}s max={max(latencies):.2f}s server_peak_mem: {mem}")
