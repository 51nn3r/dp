#!/usr/bin/env bash
# 2026-11-30 night queue: the cells testbed (cells.py, hypotheses H1-H10 in NOTES_cells.md).
#   mkdir -p runs/cells && nohup ./cells.sh --gpu 0,1 > runs/cells/all.out 2>&1 &
#   ./cells.sh --gpu 0 --dry      prints the queue, runs nothing
#   --slots N: runs at once per card (default 6); --seeds "0 1 2"
# A job whose result exists is skipped. Queue: runs/cells/queue.txt; results: runs/cells/NAME.json, .log;
# tables: python3 cells.py --summary runs/cells (also written at the end: runs/cells/summary.txt).
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=6; SEEDS="0 1 2"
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
  echo "usage: $0 --gpu N[,M...] [--slots K] [--seeds \"0 1 2\"] [--dry]"; exit 2
fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
OUT=runs/cells
mkdir -p -m 700 runs "$OUT"
QUEUE=$OUT/queue.txt
IFS=, read -ra CARDS <<< "$GPU"
PIDS=(); CARD=""
COUNT=0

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

job() {   # job NAME ARGS...
  local name=$1; shift
  COUNT=$((COUNT + 1))
  if [ -e "$OUT/$name.json" ]; then echo "$(date '+%F %T') skip $name: its result exists" | tee -a "$QUEUE"; return; fi
  if [ $DRY -eq 1 ]; then echo "start $name: $PY cells.py $*"; return; fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY cells.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" cells.py --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1 < /dev/null
    echo "$(date '+%F %T') end $name, exit $?" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}

# programs: name | arguments
PROGS_DIAG="chain3:--program chain --nodes 3 --scratch 2|chain5:--program chain --nodes 5 --scratch 2|tree3:--program tree --nodes 3 --scratch 1|tree7:--program tree --nodes 7 --scratch 1"
each() {   # each "name:args|name:args" -> lines "name args"
  echo "$1" | tr '|' '\n' | sed 's/:/ /'
}

for s in $SEEDS; do
  # H1 H2 H3 H9: V and Shapley over cells on a noisy oracle system
  while read -r pn pa; do
    for eps in 0.1 0.3; do job "diag_${pn}_eps${eps}_s$s" --exp diag $pa --eps "$eps" --updates 1500 --seed "$s"; done
  done < <(each "$PROGS_DIAG")
done

for s in $SEEDS; do
  # H5 H10: experts learn (oracle router and writer)
  while read -r pn pa; do
    for V in loc glob end bn; do
      for sc in phi vmax; do job "experts_${pn}_${sc}-${V}_s$s" --exp experts $pa --V "$V" --score "$sc" --updates 3000 --seed "$s"; done
    done
    for arm in rl backprop supervised; do job "experts_${pn}_${arm}_s$s" --exp experts $pa --arm "$arm" --updates 3000 --seed "$s"; done
  done < <(each "chain3:--program chain --nodes 3 --scratch 2|chain5:--program chain --nodes 5 --scratch 2|tree3:--program tree --nodes 3 --scratch 1 --curriculum 0")
  # the baseline of an absent cell and the players
  for V in loc bn; do
    job "experts_chain3_phi-${V}-maskempty_s$s" --exp experts --program chain --nodes 3 --scratch 2 --V "$V" --score phi --mask empty --updates 3000 --seed "$s"
    job "experts_chain3_phi-${V}-scope_s$s" --exp experts --program chain --nodes 3 --scratch 2 --V "$V" --score phi --players scope --updates 3000 --seed "$s"
  done
done

for s in $SEEDS; do
  # H4: the router learns (fixed experts: right ones at shuffled places, broken ones)
  while read -r pn pa; do
    for V in loc glob end bn; do
      for sc in phi vmax; do job "router_${pn}_${sc}-${V}_s$s" --exp router $pa --V "$V" --score "$sc" --updates 1000 --seed "$s"; done
    done
    job "router_${pn}_rl_s$s" --exp router $pa --arm rl --updates 1000 --seed "$s"
  done < <(each "chain3:--program chain --nodes 3 --scratch 2|tree3:--program tree --nodes 3 --scratch 1 --curriculum 0")
done

for s in $SEEDS; do
  # H6: where to write (oracle router and experts; one empty cell: overwriting matters)
  while read -r pn pa; do
    for V in loc glob end bn; do job "write_${pn}_vmax-${V}_s$s" --exp write $pa --V "$V" --write_score vmax --updates 2000 --seed "$s"; done
    for V in loc glob; do job "write_${pn}_phi-${V}-scope_s$s" --exp write $pa --V "$V" --write_score phi --players scope --updates 2000 --seed "$s"; done
    for arm in rl random oracle; do job "write_${pn}_${arm}_s$s" --exp write $pa --arm "$arm" --updates 2000 --seed "$s"; done
  done < <(each "tree3:--program tree --nodes 3 --scratch 1 --curriculum 0|tree7:--program tree --nodes 7 --scratch 1 --curriculum 0")
done

for s in $SEEDS; do
  # H8: MoE keeps knowledge: 8 random-table ops, 1..16 experts; router and experts learn, oracle writer
  for E in 1 4 8 16; do
    for arm in phi-loc vmax-loc phi-bn; do
      sc=${arm%-*}; V=${arm#*-}
      job "moe_ops8_E${E}_${arm}_s$s" --exp moe --program chain --nodes 3 --scratch 2 --ops 8 --experts "$E" --V "$V" --score "$sc" --updates 3000 --seed "$s"
    done
    job "moe_ops8_E${E}_rl_s$s" --exp moe --program chain --nodes 3 --scratch 2 --ops 8 --experts "$E" --arm rl --updates 3000 --seed "$s"
  done
  job "moe_ops8_E8_phi-loc-nobalance_s$s" --exp moe --program chain --nodes 3 --scratch 2 --ops 8 --experts 8 --V loc --score phi --balance 0 --updates 3000 --seed "$s"
done

for s in $SEEDS; do
  # H7: everything learns: router, experts, writer, V
  while read -r pn pa; do
    for arm in phi-bn vmax-bn phi-end vmax-end phi-loc; do
      sc=${arm%-*}; V=${arm#*-}
      job "full_${pn}_${arm}_s$s" --exp full $pa --V "$V" --score "$sc" --updates 4000 --seed "$s"
    done
    job "full_${pn}_rl_s$s" --exp full $pa --arm rl --updates 4000 --seed "$s"
  done < <(each "chain3:--program chain --nodes 3 --scratch 2|tree3:--program tree --nodes 3 --scratch 1 --curriculum 0")
done

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" cells.py --summary "$OUT" > "$OUT/summary.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary.txt" | tee -a "$QUEUE"
