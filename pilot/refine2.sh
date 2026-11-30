#!/usr/bin/env bash
# 2026-11-29 day queue: phi with a fixed baseline policy (uniform, or half gate half uniform) instead of the gate
# itself: does the credit stop vanishing once the gate is sure (phi_abs 0.0012 in the night run)?
# Needs the experts of the night run (runs/refine/weights/experts_s*.npz); results go to the same folder.
#   nohup ./refine2.sh --gpu 0,1 > runs/refine/all2.out 2>&1 &      (--dry, --slots N as in refine.sh)
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=4
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --slots) SLOTS=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
if ! [[ "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]]; then echo "usage: $0 --gpu N[,M...] [--slots K] [--dry]"; exit 2; fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
OUT=runs/refine
QUEUE=$OUT/queue2.txt
if [ $DRY -eq 0 ] && ! ls $OUT/weights/experts_s0.npz > /dev/null 2>&1; then echo "no experts in $OUT/weights"; exit 1; fi
IFS=, read -ra CARDS <<< "$GPU"
PIDS=(); CARD=""
pick_card() {
  local c pid n keep
  while true; do
    for c in "${CARDS[@]}"; do
      n=0; keep=""
      for pid in ${PIDS[$c]:-}; do
        if kill -0 "$pid" 2>/dev/null; then n=$((n + 1)); keep="$keep $pid"; fi
      done
      PIDS[$c]=$keep
      if [ $n -lt "$SLOTS" ]; then CARD=$c; return; fi
    done
    wait -n 2>/dev/null || sleep 5
  done
}
job() {
  local name=$1; shift
  if [ -e "$OUT/$name.json" ]; then echo "$(date '+%F %T') skip $name: its result exists" | tee -a "$QUEUE"; return; fi
  if [ $DRY -eq 1 ]; then echo "start $name: $PY refine.py $*"; return; fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY refine.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" refine.py --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1
    echo "$(date '+%F %T') end $name, exit $?" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}
for eps in 0.03 0; do
  for base in mix uniform; do
    for s in 0 1 2 3 4; do
      job "phi_${base}_lam0.02_eps${eps}_s$s" --arm phi --baseline "$base" --seed "$s" --lam 0.02 --eps "$eps"
    done
  done
done
for s in 0 1 2 3 4; do
  job "phi_wm_mix_lam0.02_eps0.03_s$s" --arm phi_wm --baseline mix --seed "$s" --lam 0.02 --eps 0.03
done
for base in mix uniform; do
  for s in 0 1 2; do
    job "phi_${base}_lam0.05_eps0.03_s$s" --arm phi --baseline "$base" --seed "$s" --lam 0.05 --eps 0.03
  done
done
wait
if [ $DRY -eq 1 ]; then exit 0; fi
"$PY" refine.py --summary "$OUT" > "$OUT/summary.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary.txt" | tee -a "$QUEUE"
