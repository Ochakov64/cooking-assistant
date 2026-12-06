#!/usr/bin/env bash
# Demo mode (assistant/button.py): the board's button starts and ends each take, and the answers show in this
# terminal. If the SDP rig's recorder is installed (it uses the same button), it's paused until the next reboot.
# usage: assistant/demo.sh [main.py options]        default: --speaker silent --crop 180,440,0,40
set -euo pipefail
cd "$(dirname "$0")/.."
sudo systemctl stop sdp-recorder 2>/dev/null || true
sudo modprobe ledtrig-timer 2>/dev/null || true  # the LED's blink (solid blue = ready, blinking red = a take)
exec sudo .venv/bin/python -u assistant/button.py "$@"
