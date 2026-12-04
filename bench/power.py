"""Average power and energy of the board while a command runs, or while it sits idle for some seconds.

The board has no battery, but its power-management chip reports one (model "Debug_Board", ~4 V) whose current
follows the load; this reads that voltage x current ten times a second (it updates about four times a second).
Losses in the 12 V input converter aren't in it, so a USB-C meter on the power input would read higher.
usage: bench/power.py --idle 30
       bench/power.py --answers 26 -- .venv/bin/python assistant/main.py --replay ...
"""
import argparse
import subprocess
import sys
import time

SENSOR = "/sys/class/power_supply/qcom-battmgr-bat"


def watts():
    read = lambda name: int(open(f"{SENSOR}/{name}").read())
    return read("voltage_now") * -read("current_now") / 1e12  # µV x µA; the current is negative (discharging)


def joules(samples):
    """(seconds, watts) samples -> energy, by the trapezoid rule."""
    return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in zip(samples, samples[1:]))


def sample(running):
    samples = []
    while running():
        samples.append((time.perf_counter(), watts()))
        time.sleep(0.1)
    return samples


if __name__ == "__main__":
    assert joules([(0, 2), (1, 4), (3, 4)]) == 3 + 8
    p = argparse.ArgumentParser()
    p.add_argument("--idle", type=float, help="seconds to measure with nothing started")
    p.add_argument("--answers", type=int, help="how many answers the command gives, for energy per answer")
    p.add_argument("cmd", nargs="*")
    args = p.parse_args()
    if args.idle:
        end = time.perf_counter() + args.idle
        samples = sample(lambda: time.perf_counter() < end)
    else:
        proc = subprocess.Popen(args.cmd)
        samples = sample(lambda: proc.poll() is None)
        if proc.returncode:
            sys.exit(f"{args.cmd[0]} failed (exit {proc.returncode})")
    j, s = joules(samples), samples[-1][0] - samples[0][0]
    print(f"{j / s:.2f} W over {s:.0f} s = {j:.0f} J" + (f", {j / args.answers:.1f} J per answer" if args.answers else ""))
