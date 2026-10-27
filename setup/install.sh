#!/usr/bin/env bash
# One-time setup on the Rubik Pi 3 (Ubuntu 24.04): llama.cpp Snapdragon build + Python env. Re-runnable.
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_TAG=b11913  # pinned so benchmark numbers stay comparable across the project

# Camera: the Qualcomm stack (qtiqmmfsrc) comes from the qcom PPA; Python reads frames through GStreamer appsink.
# Install only this package: never let apt upgrade qcom-adreno1 or firmware here (the GPU firmware in /lib/firmware/a660_*
# was restored by hand and an upgrade can break the GPU on next boot).
dpkg -s gir1.2-gst-plugins-base-1.0 >/dev/null 2>&1 || sudo apt-get install -y --no-install-recommends gir1.2-gst-plugins-base-1.0

if [ ! -x llama.cpp/bin/llama-server ]; then
  curl -fL -o /tmp/llama.tgz "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-linux-arm64-snapdragon.tar.gz"
  mkdir -p llama.cpp && tar xzf /tmp/llama.tgz -C llama.cpp --strip-components=1 && rm /tmp/llama.tgz
fi

command -v ~/.local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# system site-packages: the camera code uses apt's python3-gi (GStreamer bindings)
[ -d .venv ] || ~/.local/bin/uv venv --python /usr/bin/python3 --system-site-packages .venv
~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
