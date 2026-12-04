#!/usr/bin/env bash
# Memory of the running assistant (run it on the board while assistant/start.sh is up, after a few turns):
# peak RAM of each process, peak GPU memory (the Adreno driver's allocations don't show up in RAM), and what's left.
# usage: bench/mem.sh | tee -a results/logs/mem.log
echo "== $(date '+%F %T')"
for pid in $(pgrep -f "llama-server|assistant/main.py"); do
  name=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -o -E 'main.py|-m [^ ]+' | head -1)
  ram=$(awk '/VmHWM/{print int($2 / 1024)}' /proc/$pid/status)
  kgsl=/sys/class/kgsl/kgsl/proc/$pid/kernel_max
  gpu=$([ -r $kgsl ] && echo $(( $(cat $kgsl) / 1048576 )) || echo 0)
  printf "%-60s peak RAM %5d MB   peak GPU %5d MB\n" "$name" "$ram" "$gpu"
done
free -m | sed -n 1,2p
