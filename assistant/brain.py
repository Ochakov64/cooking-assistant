"""The assistant's brain: recipe state, a no-LLM fast path for commands, and a Qwen3 LLM that decides when to look.

A llama.cpp grammar forces every LLM reply to be either
    LOOK: <one question for the camera>    or    SAY: <what to say out loud>
so the vision model only runs when the LLM asks for it (dynamic inference).

usage (check, then a live run against llama-server on :8080):
    .venv/bin/python assistant/brain.py [--live]
"""
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.request

LLM_URL = "http://127.0.0.1:8080"
DECIDE = r'root ::= ("LOOK: " | "SAY: ") [^\n]+'
SAY_ONLY = r'root ::= "SAY: " [^\n]+'
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
COMMANDS = [
    (re.compile(r"\b(next|done|continue|ready)\b"), "next"),
    (re.compile(r"\b(back|previous)\b"), "back"),
    (re.compile(r"\b(repeat|again|what was that)\b"), "repeat"),
    (re.compile(r"\b(ingredients|what do i need)\b"), "ingredients"),
]
RECIPES = json.load(open(os.path.join(os.path.dirname(__file__), "recipes.json")))


def sentences(chunks):
    """Turns streamed text into whole sentences, each yielded as soon as it ends."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        *done, buf = SENTENCE_END.split(buf)
        yield from (s for s in done if s.strip())
    if buf.strip():
        yield buf.strip()


class Brain:
    def __init__(self, recipes=RECIPES, url=LLM_URL, live=True):
        self.recipes, self.url, self.live = recipes, url, live  # live=False: no LLM server calls (self-check)
        self.recipe, self.step, self.history = None, 0, []

    def handle(self, text, look, timing):
        """Yields sentences to speak. look(question) returns what the camera saw; timing collects timestamps."""
        words = text.lower()
        for recipe in self.recipes:
            if any(k in words for k in recipe["keywords"]) and (
                    not self.recipe or re.search(r"\b(make|cook|start|recipe)\b", words)):
                self.recipe, self.step, self.history = recipe, 0, []
                timing["fast_path"] = "pick_recipe"
                if self.live:
                    self.warm_up()  # runs while the ingredients and step 1 are being read aloud
                yield f"Great, let's make {recipe['title']}."
                yield f"You'll need {', '.join(recipe['ingredients'])}."
                yield self.say_step()
                return
        # a short utterance with a command word is a command; longer ones ("what's next for the sauce?")
        # go to the LLM. Upgrade to an intent classifier only if the fast path misfires in testing.
        if self.recipe and len(words.split()) <= 4:
            for pattern, action in COMMANDS:
                if pattern.search(words):
                    timing["fast_path"] = action
                    yield self.command(action)
                    return
        yield from self.ask_llm(text, look, timing)

    def say_step(self):
        return f"Step {self.step + 1}. {self.recipe['steps'][self.step]}"

    def command(self, action):
        steps = self.recipe["steps"]
        if action == "next":
            if self.step == len(steps) - 1:
                return "That was the last step. Enjoy your meal!"
            self.step += 1
        elif action == "back":
            self.step = max(0, self.step - 1)
        elif action == "ingredients":
            return f"You need {', '.join(self.recipe['ingredients'])}."
        return self.say_step()

    def system_prompt(self):
        lines = [
            "You are a hands-free cooking assistant. Your words are read aloud, so answer in one or two short, plain sentences.",
            "You can see the stove through a camera, but only by asking it. When answering needs a look at the food "
            "(doneness, color, boiling, texture, how much is in the pan), reply \"LOOK: \" and a camera question of at most "
            "8 words. Otherwise reply \"SAY: \" and your answer. After a look you get \"CAMERA: \" with what it saw; "
            "then reply with SAY. Examples:",
            "Cook: How much salt? -> SAY: A small pinch is enough.",
            "Cook: Is the butter foaming yet? -> LOOK: Is the butter foaming?",
            "Cook: Can I use margarine instead? -> SAY: Yes, margarine works the same way here.",
        ]
        if self.recipe:
            lines.append(f"The cook is making {self.recipe['title']}. Ingredients: {', '.join(self.recipe['ingredients'])}.")
            lines += [f"Step {i + 1}: {s}" for i, s in enumerate(self.recipe["steps"])]
            lines.append(f"They are on step {self.step + 1}.")  # last, so the cached prompt prefix survives step changes
        else:
            lines.append("No recipe is chosen yet. You can guide: " + ", ".join(r["title"] for r in self.recipes) + ".")
        return "\n".join(lines)

    def post(self, body):
        body |= {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        request = urllib.request.Request(f"{self.url}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=300)

    def warm_up(self):
        """Pre-fills the LLM's prompt cache with the system prompt in the background (the first full prompt takes
        ~10 s to read on the CPU), so the cook's first question only pays for its own few tokens."""
        messages = [{"role": "system", "content": self.system_prompt()}, {"role": "user", "content": "Hi"}]
        self.warming = threading.Thread(target=lambda: self.post({"messages": messages, "max_tokens": 1}).read(),
                                        daemon=True)
        self.warming.start()

    def chat(self, messages, grammar, timing):
        """Streams the LLM's reply text chunk by chunk."""
        with self.post({"messages": messages, "grammar": grammar, "stream": True, "max_tokens": 120,
                        "temperature": 0.3}) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                if delta:
                    timing.setdefault("llm_first_token", time.perf_counter())
                    yield delta

    def ask_llm(self, text, look, timing):
        messages = [{"role": "system", "content": self.system_prompt()}, *self.history[-6:],
                    {"role": "user", "content": text}]
        stream, head = self.chat(messages, DECIDE, timing), ""
        while not head.startswith(("LOOK: ", "SAY: ")):
            head += next(stream)
        if head.startswith("LOOK: "):
            question = (head + "".join(stream))[len("LOOK: "):].strip()
            yield "Let me take a look."  # spoken while the camera + vision model run, so the wait isn't silent
            timing["look_question"], timing["look_start"] = question, time.perf_counter()
            seen = look(question)
            timing["look_end"] = time.perf_counter()
            messages += [{"role": "assistant", "content": f"LOOK: {question}"},
                         {"role": "user", "content": f"CAMERA: {seen}"}]
            stream, head = self.chat(messages, SAY_ONLY, timing), ""
            while not head.startswith("SAY: "):
                head += next(stream)
        answer = []
        for sentence in sentences(itertools.chain([head[len("SAY: "):]], stream)):
            answer.append(sentence)
            yield sentence
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": "SAY: " + " ".join(answer)}]


if __name__ == "__main__":
    assert list(sentences(["Stir it. Then ", "wait! Done"])) == ["Stir it.", "Then wait!", "Done"]
    brain, t = Brain(live=False), {}
    no_llm = lambda q: (_ for _ in ()).throw(AssertionError("fast path must not look"))
    assert list(brain.handle("let's make pancakes", no_llm, t))[-1].startswith("Step 1.")
    assert list(brain.handle("next", no_llm, t)) == [brain.say_step()] and brain.step == 1
    assert list(brain.handle("go back", no_llm, t)) and brain.step == 0
    print("brain self-check ok")

    if "--live" in sys.argv:
        brain = Brain()
        list(brain.handle("let's make pancakes", no_llm, {}))
        brain.warming.join()  # stands in for the ~10 s of reading the ingredients and step 1 aloud
        fake_camera = lambda q: "The pan has golden pancakes with bubbles on top and dry edges."
        for text in ["How long should I whisk?", "Is my pancake ready to flip?", "Can I use oat milk instead?",
                     "Does the butter look melted?"]:
            t, said = {"start": time.perf_counter()}, []
            for sentence in brain.handle(text, fake_camera, t):
                said.append(sentence)
                t.setdefault("first_sentence", time.perf_counter())  # the speaker could start here
            looked = f"  [looked: {t['look_question']}]" if "look_question" in t else ""
            print(f"> {text}{looked}\n  {' '.join(said)}\n  first token {t['llm_first_token'] - t['start']:.1f}s, "
                  f"first sentence {t['first_sentence'] - t['start']:.1f}s, total {time.perf_counter() - t['start']:.1f}s")
