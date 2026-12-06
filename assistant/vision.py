"""Asks the vision model (SmolVLM2 served by llama-server) about one camera frame.

The assistant uses describe(): on the board's stove, SmolVLM2-500M answered most yes/no and either-or questions with
the first option ("Is the stove on?" yes with the stove off, "Is the egg cracked?" yes for a whole egg), but its
descriptions were right ("The egg is brown and appears to be raw"). So it describes, and the LLM judges.
ask() is the question answering that bench/bench_vlm.py measures."""
import base64
import json
import urllib.request

VLM_URL = "http://127.0.0.1:8081"


# no list of states to pick from: the model echoed one back ("The egg is not raw, liquid, or cooked.")
DESCRIBE = "Describe in two or three sentences what is in the pan or pot: what food it is, its color and its shape."


def describe(jpeg_bytes, url=VLM_URL):
    """What the camera sees in the pan or pot, for the LLM to judge."""
    return ask(DESCRIBE, jpeg_bytes, url, max_tokens=80, suffix="")[0]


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
