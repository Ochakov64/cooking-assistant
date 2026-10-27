"""Asks the vision model (SmolVLM2 served by llama-server) a question about one camera frame."""
import base64
import json
import urllib.request

VLM_URL = "http://127.0.0.1:8081"


def ask(question, jpeg_bytes, url=VLM_URL, max_tokens=48):
    """Returns (answer text, llama-server timings dict)."""
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": question + " Answer in one short sentence."}]}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,  # every look is a new frame; caching would only flatter repeat-image benchmarks
    }
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        out = json.load(response)
    return out["choices"][0]["message"]["content"].strip(), out.get("timings", {})
