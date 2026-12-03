#!/usr/bin/env bash
# 2026-12-02 queue: the Dreamer over the system's trajectories (dreamer.py, NOTES_dreamer.md): the author's 2 x 2
# (a confirmed change teaches only its expert / all earlier steps; with / without the end error at weight 0.1), the
# same with random changes, and the system without any changes (end error only). Registers without hints.
#   mkdir -p runs/dreamer && nohup ./dreamer.sh --gpu 0,1 > runs/dreamer/all.out 2>&1 &
#   ./dreamer.sh --gpu 0 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# A job whose result exists is skipped. Queue: runs/cells2/queue.txt; results: runs/cells2/NAME.json, .log;
# tables: python3 dreamer.py --summary runs/dreamer (also at the end).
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
OUT=runs/dreamer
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


prog() {   # prog NAME -> the task's arguments
  case "$1" in
    chain3) echo "--program chain --nodes 3 --S 3 --updates 3000" ;;
    chain5) echo "--program chain --nodes 5 --S 5 --updates 6000" ;;
    tree3) echo "--program tree --nodes 3 --S 3 --updates 3000" ;;
  esac
}
for s in 0 1; do
  for pn in chain3 chain5 tree3; do
    P=$(prog "$pn")
    for teach in prev all; do for end in 0 0.1; do
      job "dr_${pn}_${teach}_end${end}_dreamer_s$s" dreamer.py $P --teach "$teach" --end "$end" --proposer dreamer --seed "$s"
    done; done
  done
  for pn in chain3 chain5 tree3; do
    P=$(prog "$pn")
    for teach in prev all; do for end in 0 0.1; do
      job "dr_${pn}_${teach}_end${end}_random_s$s" dreamer.py $P --teach "$teach" --end "$end" --proposer random --seed "$s"
    done; done
    job "dr_${pn}_none_end1.0_s$s" dreamer.py $P --proposer none --end 1.0 --seed "$s"
  done
done

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" dreamer.py --summary "$OUT" > "$OUT/summary_dreamer.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_dreamer.txt" | tee -a "$QUEUE"
