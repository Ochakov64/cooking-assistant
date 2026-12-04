#!/usr/bin/env bash
# Makes the spoken test set from data/voice/utterances.tsv with six macOS voices (US, UK, Australian, Irish, Indian and
# South African English). Runs on a Mac only (it uses `say`); the output is committed so the board can replay it.
#   data/voice/<voice>/<id>.wav   16 kHz mono speech     data/voice/<voice>/<id>.txt   the reference transcript
#   data/voice/frames/<id>.jpg    the photo a look sees for that question (a link into data/vlm_smoke)
set -euo pipefail
cd "$(dirname "$0")/../data/voice"
for voice in Samantha Daniel Karen Moira Rishi Tessa; do
  mkdir -p "$voice"
  tail -n +2 utterances.tsv | while IFS=$'\t' read -r id route photo text; do
    say -v "$voice" -o "$voice/$id.wav" --file-format=WAVE --data-format=LEI16@16000 "$text"
    echo "$text" > "$voice/$id.txt"
  done
done
mkdir -p frames
tail -n +2 utterances.tsv | while IFS=$'\t' read -r id route photo text; do
  [ "$photo" = - ] || ln -sf "../../vlm_smoke/$photo" "frames/$id.jpg"
done
