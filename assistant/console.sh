#!/usr/bin/env bash
# Filming mode without the desktop. During a take the board ran short of memory (1.3 GB swapped; answers slowed from
# ~5.5 s to ~7.7 s, the worst to 17 s), and the desktop session uses ~650 MB. This switches the desktop off, starts demo
# mode (assistant/demo.sh: the button starts and ends takes) and shows its output on the monitor's text console in
# big letters. The mic is read directly (plughw), since the desktop's audio server stops with the desktop.
# usage: assistant/console.sh        filming mode on
#        assistant/console.sh off    back to the desktop
set -euo pipefail
cd "$(dirname "$0")/.."
tty=/dev/tty1

stop_demo() {
  sudo pkill -INT -f '^\.venv/bin/python -u assistant/button.py' || true  # ends a running take (it's saved), then exits
  sudo pkill -f "^tail -n \+1 -F $HOME/demo/demo-log.txt" || true
  sleep 2
}

if [ "${1:-}" = off ]; then
  stop_demo
  sudo setfont -C $tty || true  # the default console font again
  sudo systemctl start gdm
  echo "Desktop is back."
  exit 0
fi

stop_demo
sudo systemctl stop gdm
hdmi=/sys/class/drm/card0-HDMI-A-1/status
[ "$(cat $hdmi)" = connected ] || sudo sh -c "echo on > $hdmi"  # this board misses a monitor plugged in after boot
sudo chvt 1
# The kernel attaches the console to the HDMI screen only once something is written to it ("fbcon: Deferring
# console take-over"); until then fonts can't load and the monitor shows nothing.
sudo python3 -c 'import os; fd = os.open("'$tty'", os.O_RDWR); os.write(fd, b"\033[2J\033[H"); os.close(fd)'
# the screen attaches a moment later (after a boot it took long enough that loading the font straight away failed)
for _ in $(seq 25); do grep -q "frame buffer" /sys/class/vtconsole/vtcon*/name 2>/dev/null && break; sleep 0.2; done
sudo setfont -C $tty /usr/share/consolefonts/Lat15-TerminusBold32x16.psf.gz \
  || echo "big font not loaded (the console keeps its font); the demo runs anyway"
sudo sh -c "TERM=linux setterm --blank 0 --powerdown 0 --cursor off > $tty < $tty; printf '\033[2J\033[H' > $tty"
mkdir -p ~/demo
(setsid assistant/demo.sh --speaker silent --crop 180,440,0,40 --mic plughw:CARD=EarPods,DEV=0 \
  > ~/demo/demo-log.txt 2>&1 &)
# only the conversation on screen (what was said, the answers, take start and end); every line is still in each
# take's log.txt
sudo setsid sh -c "tail -n +1 -F $HOME/demo/demo-log.txt 2>/dev/null | grep --line-buffered -P '^(\\x1b\\[2J\\x1b\\[H)?(you>|bot>|===|Listening|Ready)' | sed -u 's/^you>/\\nyou>/' > $tty" \
  < /dev/null > /dev/null 2>&1 &
echo "Filming mode on: the monitor shows the assistant, the button starts and ends takes."
echo "Back to the desktop: assistant/console.sh off"
