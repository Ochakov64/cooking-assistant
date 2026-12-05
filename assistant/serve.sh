#!/usr/bin/env bash
# (Re)starts a llama-server on PORT, pinned to the fast Cortex-A78 cores (4-7), and waits until it is healthy.
# One already serving PORT with the same arguments is kept, so a second take starts without reloading the model.
# usage: assistant/serve.sh PORT LOGFILE <llama-server args...>
#   e.g. assistant/serve.sh 8081 results/logs/vlm.log -c 2048 -m models/vlm/X.gguf --mmproj models/vlm/mmproj-X.gguf
set -euo pipefail
cd "$(dirname "$0")/.."
port=$1 log=$2
shift 2

for pid in $(pgrep -x llama-server || true); do  # stop only the server already on this port
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline")
  if [[ "$cmd" == *"--port $port "* ]]; then
    [[ "$cmd" == *"--port $port $* "* ]] && curl -sf "localhost:$port/health" > /dev/null && exit 0
    kill "$pid"
    while kill -0 "$pid" 2>/dev/null; do sleep 0.2; done
  fi
done

mkdir -p "$(dirname "$log")"
(setsid nohup taskset -c 4-7 llama.cpp/bin/llama-server -t 4 --port "$port" "$@" > "$log" 2>&1 < /dev/null &)
for _ in $(seq 180); do
  curl -sf "localhost:$port/health" > /dev/null && exit 0
  sleep 1
done
echo "llama-server on :$port is not healthy; last log lines:" >&2
tail -5 "$log" >&2
exit 1
