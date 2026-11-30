#!/usr/bin/env bash
# 2026-11-29. Fetch the weights of the diffusion chat copy of ModernBERT-large (dllm-hub/ModernBERT-large-chat-v0.1,
# Apache-2.0, base answerdotai/ModernBERT-large) on the server, once. Only data: model.safetensors, config.json,
# tokenizer.json and the model card README.md (the license); no code, no pickle. The revision is pinned and every
# file is checked (sha256 for the weights, git blob sha1 for the small files). Originals are read-only; fine-tuned
# copies are saved elsewhere (runs/kk/weights).
#   ./weights.sh             into ~/llm_weights/originals/modernbert-large-chat-v0.1/
#   ./weights.sh --check     check the cache only, download nothing
set -euo pipefail
DIR="$HOME/llm_weights"
ONLY=""
CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DIR=${2:?}; shift 2 ;;
    --check) CHECK=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
PY=python3
for v in "$(dirname "$0")/../venv" "$(dirname "$0")/../sleepwalker/venv"; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done

# name | repo | revision | file:size:hash ... (hash: 64 hex = sha256, 40 hex = git blob sha1)
MODELS=(
  "modernbert-large-chat-v0.1|dllm-hub/ModernBERT-large-chat-v0.1|b4ca339e8d572cfa74433b65578fce3ef4904567|config.json:1215:1740e24cbb122e05ec73e36c6ae372615f994ac0 tokenizer.json:3583228:2f4d8583e507b7466d2490e2d6c045647a822698 README.md:7906:dcb023cafb1ea831db072b6799e4f5e6566f9d1c model.safetensors:894935312:acd3d2263bfc9acdc036e38de5d92cbe5c81c53361b4dc5269e0aa2c756af90d"
)

verify() {   # verify FILE SIZE HASH: size, hash and, for safetensors, a sane header
  "$PY" - "$@" <<'EOF'
import hashlib, json, os, struct, sys
path, size, want = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if os.path.getsize(path) != size:
    sys.exit(f"{path}: size {os.path.getsize(path)}, expected {size}")
digest = hashlib.sha256() if len(want) == 64 else hashlib.sha1(b"blob %d\0" % size)
with open(path, "rb") as f:
    for block in iter(lambda: f.read(1 << 24), b""):
        digest.update(block)
if digest.hexdigest() != want:
    sys.exit(f"{path}: hash {digest.hexdigest()}, expected {want}")
if path.endswith(".safetensors"):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    end = max(t["data_offsets"][1] for t in header.values())
    if 8 + n + end != size:
        sys.exit(f"{path}: tensors end at {8 + n + end}, file has {size}")
EOF
}

mkdir -p -m 700 "$DIR/originals"
bad=0
for row in "${MODELS[@]}"; do
  IFS='|' read -r name repo rev files <<< "$row"
  if [ -n "$ONLY" ] && ! [[ " $ONLY " == *" $name "* ]]; then continue; fi
  dest="$DIR/originals/$name"
  if [ $CHECK -eq 1 ]; then
    if ! [ -e "$dest/OK" ]; then echo "$name: missing"; bad=1; continue; fi
    for item in $files; do
      IFS=':' read -r file size hash <<< "$item"
      verify "$dest/${file##*/}" "$size" "$hash" || bad=1
    done
    echo "$name: checked"; continue
  fi
  if [ -e "$dest/OK" ]; then echo "$name: cached"; continue; fi
  if [ -d "$dest" ]; then chmod -R u+w "$dest"; fi
  mkdir -p "$dest"
  for item in $files; do
    IFS=':' read -r file size hash <<< "$item"
    local_name=${file##*/}
    if [ -e "$dest/$local_name" ] && verify "$dest/$local_name" "$size" "$hash" 2>/dev/null; then continue; fi
    echo "$name: $file ($size bytes)"
    curl -fL --retry 5 --retry-delay 10 -C - -A "weights-fetch" -o "$dest/$local_name.part" \
      "${WEIGHTS_BASE:-https://huggingface.co}/$repo/resolve/$rev/$file"
    if ! verify "$dest/$local_name.part" "$size" "$hash"; then rm -f "$dest/$local_name.part"; echo "$name: $file is bad, run again"; exit 1; fi
    mv "$dest/$local_name.part" "$dest/$local_name"
  done
  printf 'repo %s\nrevision %s\nfetched %s\n' "$repo" "$rev" "$(date '+%F %T')" > "$dest/OK"
  chmod 444 "$dest"/*
  chmod 555 "$dest"
  echo "$name: done"
done
exit $bad
