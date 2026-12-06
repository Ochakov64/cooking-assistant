"""Hands-free cooking assistant: talk through the headset, hear the answer, and the brain looks through the camera
when a question needs eyes.

On the Pi, from ~/Desktop/590D:
    assistant/start.sh [options]     # starts the brain and vision model servers, then this
Options:
    --no-camera              voice only (the vision model isn't started)
    --mic / --speaker DEV    ALSA devices (`arecord -L` / `aplay -L`); --speaker none: nothing played and no
                             waiting (benchmarks); --speaker silent: nothing played, but each answer takes as long
                             as saying it would (a demo filmed without a speaker, the voice added afterwards)
    --save DIR               keeps the session for a demo video (assistant/session.py): the mic, the assistant's
                             voice on the same timeline, one WAV per sentence, and subtitles
    --replay A.wav B.wav     questions from 16 kHz WAV files instead of the mic; with --frames DIR, a look sees
                             DIR/<wav name>.jpg instead of the camera
    --tag NAME               labels this run in the log
Each turn's stage times go to results/logs/turns.csv, counted from the moment the cook stopped talking.
"""
import argparse
import csv
import os
import signal
import time

import numpy as np

import listen
import stt
import tts
import vision
from brain import Brain
from session import Session

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOG = os.path.join(ROOT, "results", "logs", "turns.csv")
FIELDS = ["when", "tag", "input", "speech_s", "heard", "route", "stt_s", "first_token_s", "look_s",
          "first_sentence_s", "first_audio_s", "total_s", "said"]


def replay(paths):
    for path in paths:
        rate, samples = stt.read_wav(path)
        assert rate == listen.RATE, f"{path}: needs 16 kHz"
        yield os.path.splitext(os.path.basename(path))[0], samples


def main():
    # Ctrl+C, or the demo button (assistant/button.py), ends the session and saves it. Python ignores Ctrl+C when
    # it was started with it ignored (a background job), so ask for it explicitly.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    p = argparse.ArgumentParser()
    p.add_argument("--stt", default=f"{ROOT}/models/stt/parakeet-tdt-0.6b-v2-int8-own")
    p.add_argument("--tts", default=f"{ROOT}/models/tts/vits-piper-en_US-lessac-medium")
    p.add_argument("--vad", default=f"{ROOT}/models/vad/silero_vad.onnx")
    p.add_argument("--silence", type=float, default=0.4, help="seconds of quiet that end a question")
    # The cook into the EarPods mic measured 3,900-6,500 and talk in the background ~100 (2026-12-04), so quieter
    # speech than this is someone else or a TV. Lower it for a mic farther from the mouth.
    p.add_argument("--min-level", type=float, default=800, help="loudness (RMS, 16-bit scale) a question needs")
    p.add_argument("--mic", default="default")
    p.add_argument("--speaker", default="default")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--crop", default="0,0,0,0", help="pixels cut off the camera frame: left,right,top,bottom")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--replay", nargs="+")
    p.add_argument("--frames")
    p.add_argument("--tag", default="")
    p.add_argument("--save")
    args = p.parse_args()
    if args.save and args.replay:
        p.error("--save keeps a live session; it needs the mic, not --replay")

    session, mic = Session(args.save) if args.save else None, None
    if not args.replay:  # the mic starts first: what the cook says while the models load (~5 s) is answered, not lost
        mic = listen.Mic(args.mic, on_audio=session.heard if session else None)
    recognizer, voice = stt.load(args.stt), tts.load(args.tts)
    camera = None
    if not args.no_camera and not args.frames:
        from camera import Camera  # GStreamer + the Qualcomm camera stack: only on the board
        camera = Camera(args.camera, crop=tuple(int(c) for c in args.crop.split(",")))
    brain = Brain(camera=not args.no_camera)
    if not args.replay:
        brain.warm_up()  # the first question of a session only pays for its own words, not the whole system prompt
    if args.replay:
        source = replay(args.replay)
    else:
        source = ((None, s) for s in mic.turns(listen.load_vad(args.vad, args.silence), tick_s=0.2))
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    new_log = not os.path.exists(LOG)
    log = csv.DictWriter(open(LOG, "a", newline="", buffering=1), FIELDS)
    if new_log:
        log.writeheader()
    print('Listening. Try: "let\'s make scrambled eggs", "next", "is the butter melted?", "set a timer for 2 minutes"', flush=True)

    def started(sentence, rate, samples):  # the text shows when its voice starts, not when the brain wrote it
        print(f"bot> {sentence}", flush=True)
        if session:
            session.said(sentence, rate, samples)

    try:
        run(args, source, recognizer, voice, brain, camera, log, started, session, mic)
    except KeyboardInterrupt:  # Ctrl+C ends the session
        pass
    finally:
        if session:
            session.save()
            print(f"\nSession saved in {args.save}", flush=True)


def run(args, source, recognizer, voice, brain, camera, log, started, session, mic):
    for name, samples in source:
        if samples is None:  # nobody is talking: say any cooking timer that has run out
            for line in brain.due():
                mic.listening = False  # so the mic doesn't take the announcement for the cook
                print("\n     [timer]", flush=True)
                tts.speak(voice, [line], args.speaker, None, started)
                print("     [listening]", flush=True)  # the cook's turn again (demo mode's LED blinks red)
            continue
        t = {"start": time.perf_counter() - args.silence}  # the VAD waited this long to be sure the cook had stopped
        level = float(np.sqrt(np.mean(samples ** 2))) * 32768
        if name is None and level < args.min_level:
            print(f"     [ignored quiet speech (level {level:.0f}): someone in the background?]", flush=True)
            continue
        heard = stt.transcribe(recognizer, listen.RATE, samples)
        t["stt"] = time.perf_counter()
        if not heard:  # a noise with no words in it
            continue
        print(f"\nyou> {heard}", flush=True)
        said = []

        def look(question):  # the vision model describes the frame; the cook hears that and the current step
            jpeg = open(f"{args.frames}/{name}.jpg", "rb").read() if args.frames else camera.jpeg()
            seen = vision.describe(jpeg)
            print(f"     [looked for: {question} | camera: {seen}]", flush=True)
            if session:  # every frame it looked at, beside what it said about it
                session.looked(jpeg, seen)
            return seen

        def answer():
            for sentence in brain.handle(heard, look, t):
                t.setdefault("first_sentence", time.perf_counter())
                said.append(sentence)
                yield sentence

        try:
            tts.speak(voice, answer(), args.speaker, t, started)
        except Exception as e:  # one failed turn (e.g. a model server restarting) shouldn't end the cooking session
            print(f"     [error: {e!r}]", flush=True)
            tts.speak(voice, ["Sorry, something went wrong. Please say that again."], args.speaker, None, started)
        t["end"] = time.perf_counter()
        if args.speaker == "none" and t.get("fast_path") == "pick_recipe":
            brain.warming.join()  # nothing was read aloud, so wait for the warm-up the way reading step 1 would

        since = lambda key: f"{t[key] - t['start']:.2f}" if key in t else ""
        route = t.get("fast_path") or ("look" if "look_question" in t else "llm")
        row = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag, "input": name or "mic",
               "speech_s": f"{len(samples) / listen.RATE:.2f}", "heard": heard, "route": route,
               "stt_s": since("stt"), "first_token_s": since("llm_first_token"),
               "look_s": f"{t['look_end'] - t['look_start']:.2f}" if "look_end" in t else "",
               "first_sentence_s": since("first_sentence"), "first_audio_s": since("first_audio"),
               "total_s": since("end"), "said": " ".join(said)}
        log.writerow(row)
        print(f"     [{route}: text {row['stt_s']} s, voice starts {row['first_audio_s']} s, "
              f"done {row['total_s']} s after you stopped]", flush=True)
        if session:
            session.save()  # after every turn, so a crash or a pulled plug keeps what was filmed so far
        print("     [listening]", flush=True)  # the cook's turn again (demo mode's LED blinks red)


if __name__ == "__main__":
    main()
