"""The assistant's brain: recipe state, a no-LLM fast path for commands, and a Qwen3 LLM that decides what to do.

A llama.cpp grammar forces every LLM reply to start with one of
    SAY: <what to tell the cook>
    RECIPE: <a dish the cook wants to start>   (a dish with no saved recipe gets one written by the LLM and saved)
    LOOK: <one question for the camera>        (only when the camera is on)
so the vision model only runs when the LLM asks for it (dynamic inference).

usage (check, then a live run against llama-server on :8080):
    .venv/bin/python assistant/brain.py [--live]
"""
import io
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.request

LLM_URL = "http://127.0.0.1:8080"
RECIPES_PATH = os.path.join(os.path.dirname(__file__), "recipes.json")
RECIPE_SCHEMA = {"type": "object", "required": ["ingredients", "steps"], "properties": {
    "ingredients": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 12},
    "steps": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 8}}}
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
ADD_EXAMPLE = [  # one worked example: small models copy a shown answer far better than they follow a description
    {"role": "user", "content": "The cook is making pasta. Ingredients: 200 grams of spaghetti, salt.\n"
     "Step 1: Bring a large pot of salted water to a boil.\nStep 2: Add the spaghetti and cook for about 9 minutes.\n"
     "Step 3: Drain the spaghetti and serve.\nThey are on step 1. The cook said: \"I've got garlic and parmesan.\""},
    {"role": "assistant", "content": json.dumps({"additions": [
        {"ingredients": "garlic", "after_step": 2,
         "step": "While it cooks, fry 2 sliced garlic cloves in a little oil on low heat for 2 minutes, until pale golden."},
        {"ingredients": "parmesan", "after_step": 3, "step": "Toss the spaghetti with the garlic and grate parmesan over it."}]})},
]
HAVE = re.compile(r"\bi (also )?(have|got|found)\b(?! to\b)|\bi've (also )?(got|found)\b")  # not "do I have to"


def additions_schema(first, last):
    """New steps for extra ingredients, each placed right after a step from `first` to `last`."""
    return {"type": "object", "required": ["additions"], "properties": {"additions": {
        "type": "array", "maxItems": 3, "items": {"type": "object", "required": ["ingredients", "after_step", "step"],
            "properties": {"ingredients": {"type": "string"},
                           "after_step": {"type": "integer", "minimum": first, "maximum": last},
                           "step": {"type": "string"}}}}}}


def insert_steps(steps, additions, first):
    """steps with each addition's step put right after step `after_step` (1-based, at least `first`), in order."""
    steps = list(steps)
    for i, a in sorted(enumerate(additions), key=lambda x: (x[1]["after_step"], x[0]), reverse=True):
        steps.insert(min(max(a["after_step"], first), len(steps)), a["step"])
    return steps
COMMANDS = [
    (re.compile(r"\b(next|done|continue|ready)\b"), "next"),
    (re.compile(r"\b(back|previous)\b"), "back"),
    (re.compile(r"\b(repeat|again|what was that)\b"), "repeat"),
    (re.compile(r"\b(ingredients|what do i need)\b"), "ingredients"),
]
RECIPES = json.load(open(RECIPES_PATH))
# During a recipe, a question with one of these words gets a look: left to itself the LLM guessed ("Did I do the first
# step correctly?" -> "Yes, you cracked the eggs correctly." without looking). Amount, time and substitution
# questions don't need eyes. VERDICT questions need a recipe to compare with.
LOOK_WORDS = re.compile(r"\b(correct|correctly|right|check|verify|done|ready|cooked|burnt|burned|burning|melted|melting|"
                        r"boiling|hot|shimmer\w*|set|golden|brown|look|looks|see|liquid|enough)\b")
NOT_LOOK = re.compile(r"\b(how much|how many|how long|instead|substitute|can i (use|add)|should i add|what can|why)\b")
VERDICT = re.compile(r"\b(correct|correctly|right|check|verify)\b")
# The check after a look runs as its own request with only the step in it: with the whole recipe in the prompt, the
# brain repeated the step ("the white is set") instead of what the camera saw. "Watch for mistakes" is the cook's idea.
CHECK_PROMPT = ("You check a cook's progress from what a camera sees in the pan. Cooks often skip steps or make "
                "mistakes, so don't assume they followed the recipe. In one or two short sentences, say whether what the "
                "camera saw matches the step (start with \"That matches this step\" or \"That doesn't match this step\") "
                "and what to do. Use only what the camera saw.")
YES_NO_QUESTION = re.compile(r"^(is|are|am|do|does|did|can|could|should|will|would|was|were|has|have)\b")
UNITS = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600}
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
                "forty": 40, "forty five": 45, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90,
                "half a": 0.5, "half an": 0.5}
DURATION = re.compile(r"\b(\d+(?:\.\d+)?|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
                      + r")[\s-]*(second|sec|minute|min|hour)s?\b")


def duration(text):
    """Seconds in "1 minute and 30 seconds", "twenty seconds", "half an hour"; 0 if it names no time."""
    return sum((float(n) if n[0].isdigit() else NUMBER_WORDS[n]) * UNITS[u] for n, u in DURATION.findall(text.lower()))


def spoken(seconds):
    """90 -> "1 minute 30 seconds"."""
    seconds = round(seconds)
    parts = [(seconds // 3600, "hour"), (seconds % 3600 // 60, "minute"), (seconds % 60, "second")]
    return " ".join(f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in parts if n) or "0 seconds"


def grammar(*heads):
    """llama.cpp grammar: the reply is one line starting with one of the heads, e.g. "SAY: "."""
    return "root ::= (" + " | ".join(f'"{h}: "' for h in heads) + r") [^\n]+"


def sentences(chunks, clause_words=4):
    """Turns streamed text into pieces to say, each yielded as soon as it ends: whole sentences, except that the
    first piece ends at a comma once it has clause_words words, so the voice starts before the first sentence is
    written. Later pieces stay whole sentences, which sound smoother; they're ready in time anyway."""
    buf, first = "", True
    for chunk in chunks:
        buf += chunk
        if first and not SENTENCE_END.search(buf):
            comma = next((m for m in re.finditer(r",\s+", buf) if len(buf[:m.start()].split()) >= clause_words), None)
            if comma:
                yield buf[:comma.start() + 1]
                buf, first = buf[comma.end():], False
        *done, buf = SENTENCE_END.split(buf)
        for s in done:
            if s.strip():
                first = False
                yield s
    if buf.strip():
        yield buf.strip()


class Brain:
    def __init__(self, recipes=RECIPES, url=LLM_URL, live=True, camera=True):
        self.recipes, self.url, self.live, self.camera = recipes, url, live, camera  # live=False: no LLM server calls
        self.heads = ("LOOK", "SAY", "RECIPE") if camera else ("SAY", "RECIPE")
        self.recipe, self.step, self.history = None, 0, []
        self.heard = []  # everything the cook said this session (history restarts with each recipe; this doesn't)
        self.timers = []  # (when it runs out, time.monotonic(); how long it was set for, in seconds)
        self.timer_asked = False  # just asked "how long?": the next utterance with a time sets the timer

    def handle(self, text, look, timing):
        """Yields sentences to say. look(question) returns what the camera saw; timing collects timestamps."""
        words = text.lower()
        self.heard.append(text)
        asked, self.timer_asked = self.timer_asked, False
        if re.search(r"\btimers?\b", words) or (asked and duration(words)):  # first: "start a timer for the eggs" isn't a dish
            timing["fast_path"] = "timer"
            yield self.timer(words)
            return
        if re.search(r"\b(make|cook|start|recipe)\b", words):
            for recipe in self.recipes:
                # the dish already being cooked is skipped: "how long do I cook the eggs?" is a question, not a restart
                if recipe["title"] != (self.recipe or {}).get("title") and any(k in words for k in recipe["keywords"]):
                    timing["fast_path"] = "pick_recipe"
                    yield from self.start(recipe)
                    return
        # a short utterance with a command word is a command, unless it's a yes/no question ("are my eggs done?")
        command = len(words.split()) <= 4 and not YES_NO_QUESTION.match(words) and any(p.search(words) for p, _ in COMMANDS)
        if not self.recipe and command:
            timing["fast_path"] = "no_recipe"  # "next" with no recipe: don't let the LLM make up steps
            yield f"We haven't picked a recipe yet. Say, for example: let's make {self.recipes[-1]['title']}."
            return
        # longer utterances ("what's next for the sauce?") go to the LLM. Upgrade to an intent classifier only if the
        # fast path misfires in testing.
        if self.recipe and command:
            for pattern, action in COMMANDS:
                if pattern.search(words):
                    timing["fast_path"] = action
                    yield self.command(action)
                    return
        if self.camera and LOOK_WORDS.search(words) and not NOT_LOOK.search(words):
            if not self.recipe and VERDICT.search(words):
                timing["fast_path"] = "no_recipe"  # "is this right?" means nothing without a recipe to check against
                yield f"I can check once we've picked a recipe. Say, for example: let's make {self.recipes[-1]['title']}."
                return
            yield from self.ask_llm(text, look, timing, heads=("LOOK",))  # the brain must look, not guess
            return
        if self.recipe and HAVE.search(words):  # also "I have tomatoes, what can I do with them?"
            timing["fast_path"] = "add_ingredients"
            yield "Good, let me work that into the recipe."
            said = self.add_ingredients(text)
            if said:
                self.remember(text, said)
                yield said
                return
        yield from self.ask_llm(text, look, timing)

    def add_ingredients(self, text):
        """The cook says what else they have: the LLM works it into the rest of the recipe as new steps, after the
        one they're on. The recipe book isn't changed. Returns what to tell the cook, or None if nothing was new."""
        steps, first = self.recipe["steps"], self.step + 1
        rules = ("Work the extra ingredients the cook says they have into the rest of the recipe. For each ingredient, "
                 "or group that goes in together, give the step it goes right after and one short spoken instruction "
                 "about only the new ingredient, with the heat, the time, and how it looks when done. Put each where a "
                 "cook would: vegetables before the main ingredient, cheese and herbs near the end but before serving. "
                 "Never repeat or contradict an existing step. If they named no new ingredient, give no additions.")
        prompt = (f"The cook is making {self.recipe['title']}. Ingredients: {', '.join(self.recipe['ingredients'])}.\n"
                  + "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(steps))
                  + f"\nThey are on step {first}. The cook said: \"{text}\"")
        body = {"messages": [{"role": "system", "content": rules}, *ADD_EXAMPLE, {"role": "user", "content": prompt}],
                "max_tokens": 300, "temperature": 0,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"schema": additions_schema(first, len(steps))}}}
        with self.post(body) as response:
            additions = json.loads(json.load(response)["choices"][0]["message"]["content"])["additions"]
        for a in additions:  # drop any existing step it copied in, and a copied "Step 3:"
            for old in steps:
                a["step"] = a["step"].replace(old, "")
            a["step"] = re.sub(r"^\s*step \d+\s*[:.]\s*", "", a["step"].strip(), flags=re.IGNORECASE)
        additions = [a for a in additions if a["step"]]
        if not additions:
            return None
        new = insert_steps(steps, additions, first)
        self.recipe = {**self.recipe, "steps": new,  # a copy: the saved recipe stays as it is
                       "ingredients": self.recipe["ingredients"] + [a["ingredients"] for a in additions]}
        if self.live:
            self.warm_up()  # the system prompt lists the steps, so its cache is now stale
        placed = [f"the {a['ingredients']} as step {new.index(a['step']) + 1}" for a in additions]
        return f"Okay, I added {' and '.join(placed)}. Say next when you're ready."

    def start(self, recipe):
        self.recipe, self.step, self.history = recipe, 0, []
        if self.live:
            self.warm_up()  # runs while the ingredients and step 1 are being read aloud
        yield f"Great, let's make {recipe['title']}."
        yield f"You'll need {', '.join(recipe['ingredients'])}."
        yield self.say_step()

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

    def timer(self, words):
        """Cooking timers: "set a timer for 2 minutes", "how long is left on the timer?", "cancel the timer"."""
        if re.search(r"\b(cancel|stop|clear|off)\b", words):
            had, self.timers = self.timers, []
            return "Timer cancelled." if had else "There's no timer running."
        seconds = duration(words)
        if seconds:
            self.timers.append((time.monotonic() + seconds, seconds))
            return f"Timer set for {spoken(seconds)}."
        if not self.timers:
            self.timer_asked = True
            return "How long? Say, for example: set a timer for 2 minutes."
        return " ".join(f"{spoken(end - time.monotonic())} left on the timer for {spoken(s)}."
                        for end, s in sorted(self.timers))

    def due(self):
        """What to say for each timer that has run out; each is said once."""
        now = time.monotonic()
        done = [s for end, s in self.timers if end <= now]
        self.timers = [(end, s) for end, s in self.timers if end > now]
        return [f"Time's up! The timer for {spoken(s)} is done." for s in done]

    def find(self, dish):
        # exact title only (the prompt asks for saved names verbatim); a near-miss name writes a duplicate
        return next((r for r in self.recipes if r["title"] == dish), None)

    def write_recipe(self, dish, said=""):
        """Has the LLM write a recipe as schema-constrained JSON and saves it to recipes.json for next time.
        said: what the cook said lately, so a recipe uses the ingredients they told it they have."""
        prompt = (f"Write a simple home recipe for {dish}, the classic way it is made: the ingredients with amounts, "
                  "then 3 to 8 steps. Each step is one short spoken instruction that says the heat, the time, and how "
                  "it looks when it is done.")
        if said:
            prompt += (f' The cook said: "{said}" If they said which ingredients they have, use only those, plus salt, '
                       "pepper and water.")
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 700, "temperature": 0.3,
                "response_format": {"type": "json_schema", "json_schema": {"schema": RECIPE_SCHEMA}}}
        with self.post(body) as response:
            written = json.loads(json.load(response)["choices"][0]["message"]["content"])
        recipe = {"title": dish, "keywords": [dish], **written, "source": "written by the LLM"}
        self.recipes.append(recipe)
        with open(RECIPES_PATH + ".tmp", "w") as f:  # write then rename, so a crash can't truncate the saved recipes
            json.dump(self.recipes, f, indent=2)
        os.replace(RECIPES_PATH + ".tmp", RECIPES_PATH)
        return recipe

    def system_prompt(self):
        lines = [
            "You are a hands-free cooking assistant. Your words are read aloud, so answer in one or two short, plain sentences.",
            "When the cook wants to start cooking a dish, reply \"RECIPE: \" and the dish name (a saved recipe's exact "
            "name if it is one of them). Otherwise reply \"SAY: \" and your answer.",
        ]
        if self.camera:
            lines.append(
                "You can see the stove through a camera, but only by asking it. When answering needs a look at the food "
                "(doneness, color, boiling, texture, how much is in the pan), reply \"LOOK: \" and a camera question of "
                "at most 8 words. You can't see the stove unless you LOOK: never tell the cook that something is "
                "done, ready or correct without looking.")
        lines += [
            "Examples:",
            "Cook: Let's make chicken curry. -> RECIPE: chicken curry",
            "Cook: How much salt? -> SAY: A small pinch is enough.",
            "Cook: How do I make the sauce thicker? -> SAY: Let it simmer uncovered for a few more minutes.",
            "Cook: Can I use margarine instead? -> SAY: Yes, margarine works the same way here.",
            "Cook: I have rice, eggs and peas. What can I make? -> SAY: You could make egg fried rice.",
        ]
        if self.camera:
            lines.append("Cook: Is the butter foaming yet? -> LOOK: Is the butter foaming?")
        if self.recipe:
            lines.append(f"The cook is making {self.recipe['title']}. Ingredients: {', '.join(self.recipe['ingredients'])}.")
            lines += [f"Step {i + 1}: {s}" for i, s in enumerate(self.recipe["steps"])]
            lines.append(f"They are on step {self.step + 1}.")  # last, so the cached prompt prefix survives step changes
        else:
            lines.append("No recipe is chosen yet. Saved recipes: " + ", ".join(r["title"] for r in self.recipes)
                         + ". Any other dish is fine too. If the cook asks about steps or amounts, or whether they are "
                         "doing it right, ask which dish they want to make instead of guessing.")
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

    def chat(self, messages, grammar, timing, **options):
        """Streams the LLM's reply text chunk by chunk. grammar None: free text."""
        body = {"messages": messages, "stream": True, "max_tokens": 120, "temperature": 0.3, **options}
        if grammar:
            body["grammar"] = grammar
        with self.post(body) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                if delta:
                    timing.setdefault("llm_first_token", time.perf_counter())
                    yield delta

    def ask_llm(self, text, look, timing, heads=None):
        messages = [{"role": "system", "content": self.system_prompt()}, *self.history,
                    {"role": "user", "content": text}]
        heads = heads or self.heads
        stream, head = self.chat(messages, grammar(*heads), timing), ""
        while not head.startswith(tuple(h + ": " for h in heads)):
            head += next(stream)
        if head.startswith("RECIPE: "):
            dish = (head + "".join(stream))[len("RECIPE: "):].strip(" .").lower()
            recipe = self.find(dish)
            if not recipe:
                yield f"I don't have a recipe for {dish} yet, so I'm writing one. This takes about a minute."
                t0 = time.perf_counter()
                recipe = self.write_recipe(dish, " ".join(self.heard[-4:]))  # with what they said they have
                timing["write_recipe_s"] = time.perf_counter() - t0
            yield from self.start(recipe)
            return
        if head.startswith("LOOK: "):
            # spoken as soon as the LLM decides to look, while it finishes the camera question and the vision model runs
            yield "Let me take a look."
            question = (head + "".join(stream))[len("LOOK: "):].strip()
            timing["look_question"], timing["look_start"] = question, time.perf_counter()
            seen = look(question)  # a description of the pan: the vision model can't be trusted with the question
            timing["look_end"] = time.perf_counter()
            # What the camera sees, then the step, and the cook judges. No LLM verdict: given "an egg, which is brown
            # and round" at step 4, Qwen3-4B said "the egg white is set, but the yolk is still runny", the step's own
            # words, at full precision too.
            answer = [f"Here's what I see: {seen[0].lower()}{seen[1:]}"]
            if self.recipe:
                step = self.recipe["steps"][self.step]
                answer.append(f"This step: {step[0].lower()}{step[1:]}")
            yield from answer  # the facts first; the check runs while they're being said
            if self.recipe:
                check = [{"role": "system", "content": CHECK_PROMPT},
                         {"role": "user", "content": f"Step {self.step + 1}: {step}\nCamera: {seen}\nCook asks: {text}"}]
                for sentence in sentences(self.chat(check, None, timing, max_tokens=70, temperature=0)):
                    answer.append(sentence)
                    yield sentence
            self.remember(text, " ".join(answer))
            return
        answer = []
        for sentence in sentences(itertools.chain([head[len("SAY: "):]], stream)):
            answer.append(sentence)
            yield sentence
        self.remember(text, " ".join(answer))

    def remember(self, text, answer):
        """Adds a turn to the conversation. It's cut back in jumps (to the last 2 turns once past 4), not one turn per
        turn: a window sliding every turn changed the start of every prompt, so the LLM re-read ~200 tokens (6 s on
        the board) instead of ~35."""
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": "SAY: " + answer}]
        if len(self.history) > 8:
            self.history = self.history[-4:]


if __name__ == "__main__":
    assert list(sentences(["Stir it. Then ", "wait! Done"])) == ["Stir it.", "Then wait!", "Done"]
    assert list(sentences(["Heat the oil in a pan, ", "then add the eggs. Done."])) == [
        "Heat the oil in a pan,", "then add the eggs.", "Done."]  # the first piece ends at the comma
    assert list(sentences(["Yes, add milk. Then stir."])) == ["Yes, add milk.", "Then stir."]  # too short to split
    assert list(sentences(["Yes, add 2 tablespoons of milk, ", "then whisk. One two three four, five."])) == [
        "Yes, add 2 tablespoons of milk,", "then whisk.", "One two three four, five."]  # only the first piece
    assert grammar("LOOK", "SAY") == r'root ::= ("LOOK: " | "SAY: ") [^\n]+'
    brain, t = Brain(live=False), {}
    no_camera = lambda q: (_ for _ in ()).throw(AssertionError("must not look"))
    assert list(brain.handle("let's make pancakes", no_camera, t))[-1].startswith("Step 1.")
    assert list(brain.handle("next", no_camera, t)) == [brain.say_step()] and brain.step == 1
    assert list(brain.handle("go back", no_camera, t)) and brain.step == 0
    brain.chat = lambda *a, **k: iter(["SAY: Almost."])
    assert list(brain.handle("Can we continue?", no_camera, {})) == ["Almost."] and brain.step == 0  # a question, not "next"

    assert duration("set a timer for 2 minutes") == 120 and duration("twenty seconds") == 20
    assert duration("1 minute and 30 seconds") == 90 and duration("half a minute") == 30 and duration("an hour") == 3600
    assert duration("set a timer") == 0 and spoken(90) == "1 minute 30 seconds" and spoken(3600) == "1 hour"
    brain = Brain(live=False)
    assert list(brain.handle("start a timer for the eggs", no_camera, {}))[0].startswith("How long?")  # not a recipe
    assert brain.recipe is None and list(brain.handle("Set a timer for 20 seconds.", no_camera, {})) == [
        "Timer set for 20 seconds."]
    assert brain.due() == [] and "left on the timer for 20 seconds" in next(brain.handle("how long is left on the timer?", no_camera, {}))
    brain.timers = [(time.monotonic() - 1, 20)]  # ran out a second ago
    assert brain.due() == ["Time's up! The timer for 20 seconds is done."] and brain.due() == []
    assert list(brain.handle("cancel the timer", no_camera, {})) == ["There's no timer running."]
    assert list(brain.handle("Set the timer.", no_camera, {}))[0].startswith("How long?")  # said in two parts
    assert list(brain.handle("uh, for one minute.", no_camera, {})) == ["Timer set for 1 minute."]
    brain.timers = []

    brain = Brain(live=False, camera=False)  # text-only mode: no LOOK, and the prompt never mentions a camera
    assert "LOOK" not in brain.system_prompt() + grammar(*brain.heads)
    brain.chat = lambda messages, grammar, timing, **k: iter(["RECI", "PE: Chicken curry."])
    brain.write_recipe = lambda dish, said="": {"title": dish, "keywords": [dish], "ingredients": ["chicken"],
                                                "steps": ["Brown the chicken."]}
    said = list(brain.handle("I'd love some chicken curry tonight", no_camera, {}))
    assert said[0].startswith("I don't have a recipe for chicken curry") and said[-1] == "Step 1. Brown the chicken."
    brain.chat = lambda *a, **k: iter(["RECIPE: pancakes"])  # a saved recipe is reused, not rewritten
    assert list(brain.handle("hmm, pancakes I think", no_camera, {}))[0] == "Great, let's make pancakes."
    brain.chat = lambda *a, **k: iter(["SAY: About two minutes a side."])  # mid-recipe question: answered, not restarted
    assert list(brain.handle("how long do I cook the pancakes for?", no_camera, {})) == ["About two minutes a side."]

    brain = Brain(live=False, camera=False)  # a new egg dish isn't scrambled eggs, and its recipe uses what they have
    brain.chat, wrote = lambda *a: iter(["RECIPE: huevos rancheros"]), []
    brain.write_recipe = lambda dish, said="": wrote.append((dish, said)) or {
        "title": dish, "keywords": [dish], "ingredients": ["2 eggs"], "steps": ["Fry the eggs."]}
    said = list(brain.handle("I want to make huevos rancheros, I have eggs, jalapenos and cheese", no_camera, {}))
    assert said[-1] == "Step 1. Fry the eggs." and wrote[0][0] == "huevos rancheros" and "jalapenos" in wrote[0][1]

    steps = ["a", "b", "c"]  # extra ingredients go after the step the cook is on, in the order given
    assert insert_steps(steps, [{"after_step": 2, "step": "x"}, {"after_step": 2, "step": "y"}], 1) == ["a", "b", "x", "y", "c"]
    assert insert_steps(steps, [{"after_step": 3, "step": "z"}, {"after_step": 0, "step": "w"}], 2) == ["a", "b", "w", "c", "z"]
    brain = Brain(live=False, camera=False)
    list(brain.handle("let's make sunny side up eggs", no_camera, {}))
    book_steps = list(brain.recipe["steps"])
    brain.post = lambda body: io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps({"additions": [
        {"ingredients": "tomato and jalapeno", "after_step": 2, "step": "Add the tomato and jalapeno."}]})}}]}).encode())
    t = {}
    said = list(brain.handle("I also have tomatoes and jalapenos", no_camera, t))
    assert t["fast_path"] == "add_ingredients" and said[-1].startswith("Okay, I added the tomato and jalapeno as step 3")
    assert brain.recipe["steps"][2] == "Add the tomato and jalapeno." and RECIPES[-1]["steps"] == book_steps  # book unchanged
    assert list(brain.handle("next", no_camera, {})) == ["Step 2. " + book_steps[1]]
    brain.chat = lambda *a, **k: iter(["SAY: Only if you like."])  # a question with "I have" stays a question
    assert list(brain.handle("Do I have to flip them?", no_camera, {})) == ["Only if you like."]
    assert HAVE.search("i also found tomatoes") and HAVE.search("i've got cheese") and not HAVE.search("do i flip")
    assert list(brain.handle("how long do I cook the sunny side eggs?", no_camera, {})) == ["Only if you like."]  # no restart

    brain = Brain(live=False)  # a look: the filler first, then what the camera sees (no recipe: no step)
    replies = iter([iter(["LOOK: Is it ", "boiling?"])])
    brain.chat, asked = lambda *a: next(replies), []
    said = list(brain.handle("is the water boiling", lambda q: asked.append(q) or "A pot of boiling water.", {}))
    assert said == ["Let me take a look.", "Here's what I see: a pot of boiling water."] and asked == ["Is it boiling?"], said
    brain = Brain(live=False)  # a yes/no from the camera is said as it is, without asking the LLM again
    replies = iter([iter(["LOOK: Are the whites set?"])])
    brain.chat = lambda *a, **k: next(replies)
    brain = Brain(live=False)  # during a recipe: what the camera sees, then the current step; the cook judges
    list(brain.handle("let's make sunny side up eggs", no_camera, {}))
    replies, checked = iter([iter(["LOOK: Are the whites set?"]), iter(["That doesn't match this step: ", "crack it first."])]), []
    brain.chat = lambda messages, g, t, **k: (g or checked.append(messages), next(replies))[1]
    said = list(brain.handle("what do the eggs look like now", lambda q: "The pan contains an egg, which is brown.", {}))
    assert said == ["Let me take a look.", "Here's what I see: the pan contains an egg, which is brown.",
                    "This step: " + RECIPES[-1]["steps"][0][0].lower() + RECIPES[-1]["steps"][0][1:],
                    "That doesn't match this step: crack it first."], said
    assert checked[0][0]["content"] == CHECK_PROMPT and "Camera: The pan contains an egg" in checked[0][1]["content"]
    assert "Step 2" not in checked[0][1]["content"]  # only the current step, not the whole recipe
    for q in ["Is this correct what I'm doing?", "Am I doing it right?", "Are my eggs done?", "Is this how it should look?",
              "Did I do the first step correctly?", "Check.", "Is there still liquid egg in the pan?", "Is the water boiling yet?",
              "Is there enough water in the pot?", "Are the pancakes burnt?", "Do these look golden brown?"]:
        assert LOOK_WORDS.search(q.lower()) and not NOT_LOOK.search(q.lower()), q
    for q in ["Should I add milk to the eggs?", "How long do I cook the eggs for?", "Can I add cheese to the eggs?",
              "Why are my eggs watery?", "How much salt goes in the water?", "What can I use instead of parsley?",
              "Can I use oat milk instead?", "What should I serve them with?", "Is it ok to use butter instead?"]:
        assert not LOOK_WORDS.search(q.lower()) or NOT_LOOK.search(q.lower()), q
    assert HAVE.search("i have some tomatoes, what can i do with them?") and not HAVE.search("do i have to flip them?")
    brain = Brain(live=False, camera=False)
    for _ in range(5):
        brain.remember("q", "a")
    assert len(brain.history) == 4  # 10 messages: cut back in a jump to the last 4
    brain.remember("q", "a")
    assert len(brain.history) == 6  # then it grows again, so the prompt's start stays the same for a few turns
    brain = Brain(live=False)  # a check with no recipe asks for one; with a recipe it must look
    assert list(brain.handle("Is this correct what I'm doing?", no_camera, {}))[0].startswith("I can check once")
    list(brain.handle("let's make sunny side up eggs", no_camera, {}))
    grammars = []
    brain.chat = lambda messages, g, t, **k: grammars.append(g) or iter(["LOOK: Is the egg in the pan?"] if g else ["That doesn't match this step."])
    said = list(brain.handle("Is this correct what I'm doing?", lambda q: "An egg in its shell.", {}))
    assert said[1] == "Here's what I see: an egg in its shell." and said[-1] == "That doesn't match this step."
    assert grammars == [grammar("LOOK"), None], grammars
    brain = Brain(live=False)  # no recipe yet: a command asks for a dish instead of letting the LLM invent steps
    assert list(brain.handle("Next.", no_camera, t := {})) == [
        "We haven't picked a recipe yet. Say, for example: let's make sunny side up eggs."] and t["fast_path"] == "no_recipe"
    print("brain self-check ok")

    if "--live" in sys.argv:
        brain = Brain()
        list(brain.handle("let's make pancakes", no_camera, {}))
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
