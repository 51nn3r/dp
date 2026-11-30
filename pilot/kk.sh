#!/usr/bin/env bash
# OBSOLETE since 2026-11-30: kkroute.py defaults changed (sizes 2..8, out runs/kk2); use kk2.sh.
# 2026-11-29 queue (gate reruns 2026-11-30: credit scaled by the spread of R and clipped, lr 1e-4, progress arms, moves next/repeat/skip/back/STOP): knights and knaves with ModernBERT, step = block (kkroute.py, NOTES_kk.md).
# Needs the weights: ./weights.sh once. Phase 1: probe (no training). Phase 2: fine-tuning, one seed per card.
# Phase 3: the gate on the frozen fine-tuned model, every arm, 2 seeds.
#   mkdir -p runs/kk && nohup ./kk.sh --gpu 0,1 > runs/kk/all.out 2>&1 &      (--dry, --slots N)
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=2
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
OUT=runs/kk
mkdir -p -m 700 runs "$OUT"
QUEUE=$OUT/queue.txt
if [ $DRY -eq 0 ] && ! [ -e "$HOME/llm_weights/originals/modernbert-large-chat-v0.1/OK" ]; then
  echo "no weights: run ./weights.sh first"; exit 1
fi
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
  if [ $DRY -eq 1 ]; then echo "start $name: $PY kkroute.py $*"; return; fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY kkroute.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" kkroute.py --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1
    echo "$(date '+%F %T') end $name, exit $?" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}
SAVE=$SLOTS
job probe_s0 --stage probe
wait
SLOTS=1
for s in 0 1; do job "sft_s$s" --stage sft --seed "$s"; done
wait
SLOTS=$SAVE
for s in 0 1; do
  job "terminal_s$s" --stage gate --arm terminal --seed "$s"
  job "phi_mix_s$s" --stage gate --arm phi --baseline mix --seed "$s"
  job "critic0_s$s" --stage gate --arm critic0 --seed "$s"
  job "phi_lag_s$s" --stage gate --arm phi --baseline lag --seed "$s"
  job "phi_self_s$s" --stage gate --arm phi --baseline self --seed "$s"
  job "noop_s$s" --stage gate --arm noop --seed "$s"
  job "terminal_prog_s$s" --stage gate --arm terminal --progress --seed "$s"
  job "phi_self_prog_s$s" --stage gate --arm phi --baseline self --progress --seed "$s"
done
wait
echo "$(date '+%F %T') all done" | tee -a "$QUEUE"
