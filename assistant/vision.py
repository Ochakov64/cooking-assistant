"""Asks the vision model (VisionPsy2-850M served by llama-server) about one camera frame.

The assistant uses describe(): the cook hears the description, not a yes/no. On the board's stove the vision models
answered yes/no questions wrongly half the time ("Is the stove on?" yes with the stove off), while descriptions were
right. VisionPsy2-850M replaced SmolVLM2-500M (2026-12-06): on the empty stovetop SmolVLM2 described "a dark liquid,
possibly oil", VisionPsy2 "no pan or pot visible"; it named both bowls ("Top bowl: yellow egg yolk; bottom bowl:
scrambled egg..."), and scored 8/8 on the test questions against 7/8.
ask() is the question answering that bench/bench_vlm.py measures."""
import base64
import json
import urllib.request

VLM_URL = "http://127.0.0.1:8081"


# One sentence: VisionPsy2 writes long descriptions (7-10 s on the board); this keeps a look at ~4-5 s. No list of
# states to pick from: SmolVLM2 echoed one back ("The egg is not raw, liquid, or cooked.").
DESCRIBE = "In one short sentence, say what is in the pan or on the stove: the food, its color and its shape."


def describe(jpeg_bytes, url=VLM_URL):
    """What the camera sees in the pan or pot, for the LLM to judge."""
    return ask(DESCRIBE, jpeg_bytes, url, max_tokens=40, suffix="")[0]


def ask(question, jpeg_bytes, url=VLM_URL, max_tokens=48, suffix=" Answer in one short sentence."):
    """Returns (answer text, llama-server timings dict)."""
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": question + suffix}]}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,  # every look is a new frame; caching would only flatter repeat-image benchmarks
    }
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        out = json.load(response)
    return out["choices"][0]["message"]["content"].strip(), out.get("timings", {})
