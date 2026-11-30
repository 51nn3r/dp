#!/usr/bin/env bash
# Fetch results from the server: ~/dp_pilot/runs/ -> runs_server/ (rsync, only what is new).
# Weights (*.npz, *.safetensors) only with --weights; files being written (*.tmp) never.
# Server, user and key: ../../society_private/ssh_config. Changes nothing on the server.
set -euo pipefail
SERVER=gpu4090
REMOTE_DIR=dp_pilot
cd "$(dirname "$0")"
CFG=../../society_private/ssh_config
SKIP=('*.tmp' '*.tmp.npz' '.rsync-partial')
if [ "${1:-}" != "--weights" ]; then SKIP+=('*.npz' '*.safetensors' '*.safetensors.tmp'); fi
KEY=$(awk '$1 == "IdentityFile" {print $2; exit}' "$CFG")
KEY=${KEY/#\~/$HOME}
eval "$(ssh-agent -s)" > /dev/null
trap 'ssh-agent -k > /dev/null' EXIT
ssh-add "$KEY"
mkdir -p -m 700 runs_server
rc=0
ssh -F "$CFG" "$SERVER" 'command -v rsync' > /dev/null || rc=$?
if [ $rc -eq 255 ]; then exit 255; fi                # no connection; ssh has already said why
if [ $rc -eq 0 ]; then
  rsync -rtz --partial-dir=.rsync-partial "${SKIP[@]/#/--exclude=}" -e "ssh -F $CFG" "$SERVER:$REMOTE_DIR/runs/" runs_server/
else                                                 # no rsync on the server: everything again, as one archive
  EXCLUDE=""
  for pattern in "${SKIP[@]}"; do EXCLUDE="$EXCLUDE --exclude='$pattern'"; done
  ssh -F "$CFG" "$SERVER" "cd '$REMOTE_DIR/runs' && tar -cf - $EXCLUDE ." | tar -xf - -C runs_server
fi
echo "fetched into $(pwd)/runs_server"
