#!/usr/bin/env bash
# 2026-11-30 night queue: knights and knaves 2..8 with ModernBERT, step = block (kkroute.py, NOTES_kk.md, part 2).
# Phase 1: fine-tuning from the first fine-tuned copies (runs/kk/weights/sft_s*), sizes growing 5 -> 8, the answer
# trained at every pass end, random routes with loops; one seed per card (~2 h).
# Phase 2: the gate on the frozen new copies, 8 arms x 2 seeds, 3 jobs per card, quick arms first (~3 h).
#   mkdir -p runs/kk2 && nohup ./kk2.sh --gpu 0,1 > runs/kk2/all.out 2>&1 &      (--dry, --slots N)
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=3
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
OUT=runs/kk2
mkdir -p -m 700 runs "$OUT"
QUEUE=$OUT/queue.txt
if [ $DRY -eq 0 ]; then
  if ! [ -e "$HOME/llm_weights/originals/modernbert-large-chat-v0.1/OK" ]; then echo "no weights: run ./weights.sh"; exit 1; fi
  for s in 0 1; do
    if ! [ -e "runs/kk/weights/sft_s$s.safetensors" ]; then echo "no runs/kk/weights/sft_s$s.safetensors"; exit 1; fi
  done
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
SLOTS=1
for s in 0 1; do job "sft_s$s" --stage sft --seed "$s" --init "runs/kk/weights/sft_s$s.safetensors"; done
wait
SLOTS=$SAVE
ready() {   # ready SEED: the fine-tuned copy of this seed exists (else its gate runs are skipped)
  if [ $DRY -eq 1 ] || [ -e "$OUT/weights/sft_s$1.safetensors" ]; then return 0; fi
  echo "$(date '+%F %T') no $OUT/weights/sft_s$1.safetensors: gate run skipped" | tee -a "$QUEUE"; return 1
}
# the main comparisons on both seeds first, then the rest
while read -r name args; do
  for s in 0 1; do
    if ready "$s"; then job "${name}_s$s" --stage gate $args --seed "$s"; fi
  done
done <<'LIST'
terminal --arm terminal
phi_mix --arm phi --baseline mix
noop --arm noop
terminal_prog --arm terminal --progress
phi_mix_prog --arm phi --baseline mix --progress
critic0 --arm critic0
phi_self --arm phi --baseline self
phi_lag --arm phi --baseline lag
LIST
wait
if [ $DRY -eq 1 ]; then exit 0; fi
"$PY" kkroute.py --summary "$OUT" > "$OUT/summary.out" 2>&1
echo "$(date '+%F %T') all done; table: $OUT/summary.txt" | tee -a "$QUEUE"
