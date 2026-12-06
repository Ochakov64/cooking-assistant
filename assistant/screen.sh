#!/usr/bin/env bash
# Shows demo mode's output (what the cook said, the answers, [listening] on the cook's turn) full screen, in big
# letters, on the board's monitor. For demo mode started in the background, e.g. over ssh:
#   (setsid assistant/demo.sh > ~/demo/demo-log.txt 2>&1 &); assistant/screen.sh
# This board's HDMI bridge misses a monitor plugged in after boot, so the output is switched on first if needed.
set -euo pipefail
export DISPLAY=${DISPLAY:-:0} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}
hdmi=/sys/class/drm/card0-HDMI-A-1/status
if [ "$(cat $hdmi)" != connected ]; then
  sudo sh -c "echo on > $hdmi"
  sleep 1
  xrandr --output HDMI-1 --auto
fi
exec gnome-terminal --full-screen --zoom=1.5 --title="Cooking assistant" -- \
  bash -c "tail -n 40 -F ~/demo/demo-log.txt 2>/dev/null | grep --line-buffered -P '^(\\x1b\\[2J\\x1b\\[H)?(you>|bot>|===|Listening|Ready)' | sed -u 's/^you>/\\nyou>/'"
