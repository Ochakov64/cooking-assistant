r"""Demo mode: the board's button (40-pin header pin 15 to GND, the SDP rig's button) starts the cooking assistant,
and pressing it again ends the take, which is saved in ~/demo/take-<date-time> (assistant/session.py).
The board's LED shows the state: solid blue = ready for a press, blinking blue = starting (the mic is already on,
what's said now is answered once it's ready), blinking red = the cook's turn (listening), solid red = the assistant
is answering (it ignores the mic until it's done; with no speaker, this is how the cook knows to wait).
Each take's screen output is kept in its folder as log.txt.
Run it through assistant/demo.sh: that pauses the SDP rig's recorder if it is installed (it uses the same button)
and runs this as root, which reading the pin needs. The assistant itself runs as the repo's owner, so it reaches the user's audio server
(the EarPods mic) and the GPU. A remote press: sudo pkill -USR1 -f '^\.venv/bin/python -u assistant/button.py'

usage: assistant/demo.sh [main.py options]       default: --speaker silent
"""
import os
import pwd
import signal
import subprocess
import sys
import threading
import time

import gpiod  # libgpiod 1.6, Ubuntu's python3-libgpiod

GPIO_CHIP, BUTTON_LINE = "f100000.pinctrl", 25  # header pin 15
LEDS = "/sys/class/leds"  # the board's RGB LED: red, green, blue
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
USER = pwd.getpwuid(os.stat(ROOT).st_uid)


def is_pressed(line):
    # The same trick as the SDP recorder: the header's level shifter holds the last level it saw (bias requests are
    # ignored), so drive the pin high for a moment; a released pin stays high, a held button pulls it back low.
    line.set_direction_output(1)
    time.sleep(0.001)
    line.set_direction_input()
    time.sleep(0.001)
    return line.get_value() == 0


def led(color, mode):
    """mode: "on", "off" or "blink" (1 Hz, the kernel's timer trigger). A missing LED never stops the demo."""
    try:
        with open(f"{LEDS}/{color}/trigger", "w") as f:
            f.write("timer" if mode == "blink" else "none")
        if mode != "blink":
            with open(f"{LEDS}/{color}/brightness", "w") as f:
                f.write("511" if mode == "on" else "0")
    except OSError as e:
        print(f"     [LED {color}: {e}]", flush=True)


def show(state):
    """ready: solid blue; starting: blinking blue; listening: blinking red; answering: solid red;
    off: back to the system's green heartbeat."""
    led("green", "off")
    led("red", {"listening": "blink", "answering": "on"}.get(state, "off"))
    led("blue", {"ready": "on", "starting": "blink"}.get(state, "off"))
    if state == "off":
        try:
            with open(f"{LEDS}/green/trigger", "w") as f:
                f.write("heartbeat")
        except OSError:
            pass


def presses(line, remote):
    """Yields once per press (at most one a second), or per SIGUSR1."""
    was, last = is_pressed(line), 0.0
    while True:
        pressed = is_pressed(line)
        if remote.is_set() or (pressed and not was and time.monotonic() - last > 1.0):
            remote.clear()
            last = time.monotonic()
            print(f"     [button pressed {time.strftime('%H:%M:%S')}]", flush=True)
            yield
        was = pressed
        time.sleep(0.02)


def start_take(options):
    folder = f"{USER.pw_dir}/demo/take-{time.strftime('%m%d-%H%M%S')}"
    # the screen escape at the start clears the monitor, so each take shows only its own conversation
    print(f"\033[2J\033[H=== New take (saved in {folder}). Press the button again to end it. ===", flush=True)
    env = {"HOME": USER.pw_dir, "USER": USER.pw_name, "PATH": os.environ["PATH"],
           "XDG_RUNTIME_DIR": f"/run/user/{USER.pw_uid}"}  # where the user's audio server is
    tag = ["--tag", f"demo/{os.path.basename(folder)}"]  # its turns in results/logs/turns.csv, apart from benchmarks
    for d in (os.path.dirname(folder), folder):  # made here (as root) for log.txt, so hand them to the user
        os.makedirs(d, exist_ok=True)
        os.chown(d, USER.pw_uid, USER.pw_gid)
    take = subprocess.Popen([f"{ROOT}/assistant/start.sh", "--save", folder, *tag, *options], cwd=ROOT, env=env,
                            user=USER.pw_uid, group=USER.pw_gid,
                            extra_groups=os.getgrouplist(USER.pw_name, USER.pw_gid), start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    threading.Thread(target=relay, args=(take, f"{folder}/log.txt"), daemon=True).start()
    return take


def relay(take, path):
    """Shows the take's output here and keeps it in the take's folder; the LED follows whose turn it is."""
    with open(path, "w") as log:
        os.chown(path, USER.pw_uid, USER.pw_gid)
        for line in take.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            if line.startswith("Listening") or line.strip() == "[listening]":
                show("listening")
            elif line.startswith("you>") or line.strip() == "[timer]":
                show("answering")


def end_take(take):
    os.kill(take.pid, signal.SIGINT)  # like Ctrl+C, to the assistant only (start.sh exec's it): it saves and exits
    take.wait()
    print("=== Take saved. Press the button to start the next one. ===", flush=True)


if __name__ == "__main__":
    # --crop: where the pan is in the frame for the camera mount of 2026-12-06 (re-measure if the camera moves:
    # assistant/camera.py saves /dev/shm/frame.jpg)
    options = sys.argv[1:] or ["--speaker", "silent", "--crop", "180,440,0,40"]
    chip = gpiod.Chip(GPIO_CHIP)  # kept open as long as the line is used
    line = chip.get_line(BUTTON_LINE)
    try:
        line.request(consumer="cooking-demo", type=gpiod.LINE_REQ_DIR_IN, flags=gpiod.LINE_REQ_FLAG_BIAS_PULL_UP)
    except OSError:
        sys.exit("The button is in use. Is the SDP recorder still running?  sudo systemctl stop sdp-recorder")
    remote = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: remote.set())
    signal.signal(signal.SIGINT, signal.default_int_handler)  # Ctrl+C works even if started with it ignored
    print("Ready. Press the button to start cooking.", flush=True)
    show("ready")
    take = None
    try:
        for _ in presses(line, remote):
            if take is None or take.poll() is not None:
                show("starting")
                take = start_take(options)
            else:
                end_take(take)
                take = None
                show("ready")
    except KeyboardInterrupt:
        if take is not None and take.poll() is None:
            end_take(take)
    finally:
        show("off")
