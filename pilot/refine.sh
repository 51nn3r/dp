#!/usr/bin/env bash
# 2026-11-29 night queue of the pilot (refine.py, hypotheses H1-H6 in NOTES.md).
# Phase 1: experts and world model per seed (H1 tables). Phase 2, after phase 1: the gate trained by each credit arm.
#   mkdir -p runs/refine && nohup ./refine.sh --gpu 0,1 > runs/refine/all.out 2>&1 &
#   ./refine.sh --gpu 0 --dry      prints the queue, runs nothing
#   --slots N: runs at once per card (default 4); --seeds "0 1 2 3 4" (secondary sets take the first 3)
# A job whose result exists is skipped. Queue: runs/refine/queue.txt; results: runs/refine/NAME.json, .log;
# weights: runs/refine/weights/. Tables: python3 refine.py --summary runs/refine
set -u
cd "$(dirname "$0")"
GPU=""
DRY=0
SLOTS=4
SEEDS="0 1 2 3 4"
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --slots) SLOTS=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --seeds) SEEDS=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
if ! [[ "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]] || ! [[ "$SLOTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "usage: $0 --gpu N[,M...] [--slots K] [--seeds \"0 1 2 3 4\"] [--dry]   (cards the jobs run on)"; exit 2
fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
OUT=runs/refine
mkdir -p -m 700 runs "$OUT"
QUEUE=$OUT/queue.txt
IFS=, read -ra CARDS <<< "$GPU"
PIDS=()
CARD=""
FEW=$(echo $SEEDS | cut -d' ' -f1-3)

pick_card() {   # CARD := a card with fewer than SLOTS jobs of this queue (waits for one)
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

job() {   # job NAME ARGS...: refine.py on a free card; skipped if runs/refine/NAME.json exists
  local name=$1
  shift
  if [ -e "$OUT/$name.json" ]; then
    echo "$(date '+%F %T') skip $name: its result exists" | tee -a "$QUEUE"
    return
  fi
  if [ $DRY -eq 1 ]; then
    echo "$(date '+%F %T') start $name: $PY refine.py $*" | tee -a "$QUEUE"
    return
  fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY refine.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi   # a stopped run's log
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" refine.py --name "$name" "$@" --device cuda:0 --out "$OUT" \
      > "$OUT/$name.out" 2>&1
    code=$?
    echo "$(date '+%F %T') end $name, exit $code" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}

# phase 1: experts + world model, H1
for s in $SEEDS; do job "experts_s$s" --stage experts --seed "$s" --eps_list 0.03; done
wait
echo "$(date '+%F %T') phase 1 done" | tee -a "$QUEUE"

# phase 2, main grid (H2, H3, H4, H5): every arm, with and without luck
for eps in 0.03 0; do
  for arm in terminal phi critic1 critic0 noop phi_wm; do
    for s in $SEEDS; do job "${arm}_lam0.02_eps${eps}_s$s" --arm "$arm" --seed "$s" --lam 0.02 --eps "$eps"; done
  done
done
# dearer passes
for arm in terminal phi critic1; do
  for s in $FEW; do job "${arm}_lam0.05_eps0.03_s$s" --arm "$arm" --seed "$s" --lam 0.05 --eps 0.03; done
done
# H6: no cost, and one difficulty for every task
for arm in terminal phi; do
  for s in $FEW; do job "${arm}_lam0_eps0.03_s$s" --arm "$arm" --seed "$s" --lam 0 --eps 0.03; done
  for s in $FEW; do
    job "${arm}_fixed5_lam0.02_eps0.03_s$s" --arm "$arm" --seed "$s" --lam 0.02 --eps 0.03 --chain fixed --chain_len 5
  done
done
# number of sampled coalitions
for m in 2 32; do
  for s in $FEW; do job "phi_M${m}_lam0.02_eps0.03_s$s" --arm phi --seed "$s" --lam 0.02 --eps 0.03 --M "$m"; done
done
wait
if [ $DRY -eq 1 ]; then exit 0; fi
"$PY" refine.py --summary "$OUT" > "$OUT/summary.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary.txt" | tee -a "$QUEUE"
