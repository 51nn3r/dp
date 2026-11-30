#!/usr/bin/env bash
# Upload this folder to the GPU server: one tar.gz -> scp -> unpacked over the old copy in ~/dp_pilot.
# Runs, weights and console output stay here. Server, user and key: ../../society_private/ssh_config.
#   ./push.sh          upload
#   ./push.sh --dry    list what would be uploaded, send nothing
set -euo pipefail
SERVER=gpu4090
REMOTE_DIR=dp_pilot
cd "$(dirname "$0")"
CFG=../../society_private/ssh_config
DRY=0
if [ "${1:-}" = "--dry" ]; then DRY=1; fi
TMP=.push_tmp
PKG=push_$$.tar.gz
mkdir -p "$TMP"
AGENT=0
cleanup() {
  rm -f "$TMP/$PKG"; rmdir "$TMP" 2> /dev/null || true
  if [ $AGENT -eq 1 ]; then ssh-agent -k > /dev/null; fi
}
trap cleanup EXIT
# Which code this copy is: commit (+ if uncommitted changes) and a hash of refine.py; runs record it.
{ git rev-parse --short HEAD 2> /dev/null | tr -d '\n' || true
  if [ -n "$(git status --porcelain . 2> /dev/null)" ]; then printf '+'; fi
  printf ' py %s\n' "$(cat *.py | sha256sum | cut -c1-12)"; } > VERSION
tar -czf "$TMP/$PKG" --exclude="$TMP" --exclude='push.sh' --exclude='pull.sh' --exclude='runs' --exclude='runs_server' \
    --exclude='__pycache__' --exclude='*.npz' --exclude='*.pt' --exclude='*.out' --exclude='*.tar.gz' --exclude='.env' .
if [ $DRY -eq 1 ]; then tar -tzvf "$TMP/$PKG"; exit 0; fi
KEY=$(awk '$1 == "IdentityFile" {print $2; exit}' "$CFG")
KEY=${KEY/#\~/$HOME}
eval "$(ssh-agent -s)" > /dev/null
AGENT=1
ssh-add "$KEY"
scp -F "$CFG" -q "$TMP/$PKG" "$SERVER:$PKG"
ssh -F "$CFG" "$SERVER" "mkdir -p '$REMOTE_DIR' && tar -xzf '$PKG' -C '$REMOTE_DIR' && rm -f '$PKG'"
echo "updated: $SERVER:~/$REMOTE_DIR"
