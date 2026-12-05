#!/usr/bin/env bash
# Demo mode (assistant/button.py): the board's button starts and ends each take, and the answers show in this
# terminal. Pauses the SDP recorder, which owns the button, until the next reboot (or: sudo systemctl start sdp-recorder).
# usage: assistant/demo.sh [main.py options]        default: --speaker silent
set -euo pipefail
cd "$(dirname "$0")/.."
sudo systemctl stop sdp-recorder
exec sudo .venv/bin/python -u assistant/button.py "$@"
