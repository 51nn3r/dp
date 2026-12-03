#!/usr/bin/env bash
# 2026-12-02 queue: cells part 7, a diagnostic for the no-hint system (NOTES_cells5.md, part 7): which of the
# accumulator start (--start acc) and last-step training of the experts (--train_steps last, uniform lengths) lets
# the system go past two nodes; V branching (mc-br) by default, imagination (mc-lam) and V separate as checks.
#   mkdir -p runs/cells7 && nohup ./cells7.sh --gpu 0,1 > runs/cells7/all.out 2>&1 &
#   ./cells7.sh --gpu 0 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# A job whose result exists is skipped. Queue: runs/cells2/queue.txt; results: runs/cells2/NAME.json, .log;
# tables: python3 nocheat.py --summary runs/cells7 (also at the end).
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=8
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --slots) SLOTS=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
if ! [[ "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]] || ! [[ "$SLOTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "usage: $0 --gpu N[,M...] [--slots K] [--dry]"; exit 2
fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
OUT=runs/cells7
mkdir -p -m 700 runs "$OUT"
QUEUE=$OUT/queue.txt
IFS=, read -ra CARDS <<< "$GPU"
PIDS=(); CARD=""; COUNT=0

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
    wait -n 2>/dev/null || sleep 2
  done
}

job() {   # job NAME SCRIPT ARGS...
  local name=$1 script=$2; shift 2
  COUNT=$((COUNT + 1))
  if [ -e "$OUT/$name.json" ]; then echo "$(date '+%F %T') skip $name: its result exists" | tee -a "$QUEUE"; return; fi
  if [ $DRY -eq 1 ]; then echo "start $name: $PY $script $*"; return; fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY $script $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" "$script" --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1 < /dev/null
    echo "$(date '+%F %T') end $name, exit $?" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}


# ---------------------------------------------------------------- nocheat diagnostic
d() {   # d NAME PROG NODES S UPDATES SEED [args]
  local name=$1 prog=$2 nodes=$3 S=$4 upd=$5 s=$6; shift 6
  job "nc_${prog}${nodes}_S${S}_${name}_s$s" nocheat.py --program "$prog" --nodes "$nodes" --S "$S" --updates "$upd" --seed "$s" "$@"
}
LAST="--train_steps last --lengths uniform --gate_freeze 0"
for s in 0 1; do
  # A: start (x / acc) x expert training (all steps, mixed lengths / last step, uniform lengths); V same, mc-br
  for p in "chain 3 3 5000" "chain 5 5 8000"; do
    set -- $p
    d "same_mc-br_acc-last" "$1" "$2" "$3" "$4" "$s" --V same --vtrain mc-br --start acc $LAST
    d "same_mc-br_x-last" "$1" "$2" "$3" "$4" "$s" --V same --vtrain mc-br --start x $LAST
    d "same_mc-br_acc-all" "$1" "$2" "$3" "$4" "$s" --V same --vtrain mc-br --start acc
    d "same_mc-br_x-all" "$1" "$2" "$3" "$4" "$s" --V same --vtrain mc-br --start x
  done
done
for s in 0 1; do
  # B: V training by imagination (Dreamer) or by MC only, instead of real branches; C: V separate
  d "same_mc-lam_acc-last" chain 5 5 8000 "$s" --V same --vtrain mc-lam --start acc $LAST
  d "same_mc_acc-last" chain 5 5 8000 "$s" --V same --vtrain mc --start acc $LAST
  d "sep_mc-br_acc-last" chain 5 5 8000 "$s" --V sep --vtrain mc-br --start acc $LAST
  # D: trees (no accumulator form); E: tight memory
  d "same_mc-br_x-last" tree 3 3 5000 "$s" --V same --vtrain mc-br $LAST
  d "same_mc-br_x-all" tree 3 3 5000 "$s" --V same --vtrain mc-br
  d "same_mc-br_acc-last" chain 5 2 8000 "$s" --V same --vtrain mc-br --start acc $LAST
done

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" nocheat.py --summary "$OUT" > "$OUT/summary_nocheat.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_nocheat.txt" | tee -a "$QUEUE"
