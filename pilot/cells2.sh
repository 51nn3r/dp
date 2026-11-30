#!/usr/bin/env bash
# 2026-11-30 queue: cells part 2 (cells2.py, hypotheses in NOTES_cells2.md).
#   mkdir -p runs/cells2 && nohup ./cells2.sh --gpu 0,1 > runs/cells2/all.out 2>&1 &
#   ./cells2.sh --gpu 0 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# A job whose result exists is skipped. Queue: runs/cells2/queue.txt; results: runs/cells2/NAME.json, .log;
# tables: python3 cells2.py --summary runs/cells2 (also written at the end: runs/cells2/summary.txt).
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
OUT=runs/cells2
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

job() {   # job NAME ARGS...
  local name=$1; shift
  COUNT=$((COUNT + 1))
  if [ -e "$OUT/$name.json" ]; then echo "$(date '+%F %T') skip $name: its result exists" | tee -a "$QUEUE"; return; fi
  if [ $DRY -eq 1 ]; then echo "start $name: $PY cells2.py $*"; return; fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY cells2.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" cells2.py --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1 < /dev/null
    echo "$(date '+%F %T') end $name, exit $?" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}

GARMS="vmax phi-zero phi-random phid-zero phid-random"
G="--exp2 graph --updates 1500 --batch 256 --eval_every 50"
# K1 K5: known graph, exact V (optimal V*, or the uniform policy's V)
for s in 0 1 2 3 4; do
  for v in star uniform; do for a in $GARMS; do job "graph_${v}_${a}_s$s" $G --g_value "$v" --g_arm "$a" --seed "$s"; done; done
done
# K2: noisy V*;  K3: two distractor cells;  K4: two agents acting at once (and with noise)
for s in 0 1 2 3 4; do
  for n in 0.05 0.1 0.2; do for a in $GARMS; do job "graph_noise${n}_${a}_s$s" $G --g_noise "$n" --g_arm "$a" --seed "$s"; done; done
  for a in $GARMS; do job "graph_distract2_${a}_s$s" $G --g_distract 2 --g_arm "$a" --seed "$s"; done
  for a in $GARMS; do job "graph_agents2_${a}_s$s" $G --g_agents 2 --g_actions 5 --g_arm "$a" --seed "$s"; done
  for a in $GARMS; do job "graph_agents2_noise0.1_${a}_s$s" $G --g_agents 2 --g_actions 5 --g_noise 0.1 --g_arm "$a" --seed "$s"; done
done

PROG_chain3="--program chain --nodes 3 --scratch 2"
PROG_chain5="--program chain --nodes 5 --scratch 2"
PROG_tree3="--program tree --nodes 3 --scratch 1"
PROG_tree7="--program tree --nodes 7 --scratch 1"
progs() { for p in "$@"; do eval "echo $p \$PROG_$p"; done; }

for s in 0 1 2; do
  # P2: experts without an oracle (learned V), and the Bellman ablation (D1: goal vs bn2 = imagination or not)
  while read -r pn pa; do
    for V in goal bn2 endtd; do for sc in phi vmax; do
      job "learn_experts_${pn}_${V}-${sc}_s$s" --exp2 experts $pa --V "$V" --score "$sc" --updates 4000 --seed "$s"
    done; done
  done < <(progs chain3 chain5 tree3)
  for V in goal bn2; do
    job "learn_experts_chain5_${V}-vmax-nobellman_s$s" --exp2 experts $PROG_chain5 --V "$V" --score vmax --bellman 0 --updates 4000 --seed "$s"
  done
done

for s in 0 1 2; do
  # S1: Shapley check: experts learn while earlier steps are corrupted with chance q
  for q in 0 0.2 0.4; do
    for V in glob loc goal bn2 endtd; do for sc in phi vmax; do
      job "check_chain3_q${q}_${V}-${sc}_s$s" --exp2 experts $PROG_chain3 --V "$V" --score "$sc" --corrupt "$q" --updates 3000 --seed "$s"
    done; done
    for V in loc goal bn2; do for sc in phi vmax; do
      job "check_chain5_q${q}_${V}-${sc}_s$s" --exp2 experts $PROG_chain5 --V "$V" --score "$sc" --corrupt "$q" --updates 3000 --seed "$s"
    done; done
  done
done

for s in 0 1 2; do
  # P3: everything learns without an oracle
  while read -r pn pa; do
    for V in goal bn2 endtd; do for sc in phi vmax; do
      job "learn_full_${pn}_${V}-${sc}_s$s" --exp2 full $pa --V "$V" --score "$sc" --updates 6000 --seed "$s"
    done; done
    job "learn_full_${pn}_rl_s$s" --exp2 full $pa --arm rl --updates 6000 --seed "$s"
  done < <(progs chain3 tree3)
  # P1: quality of the learned V's on a noisy oracle system
  while read -r pn pa; do
    for eps in 0.1 0.3; do job "vdiag_${pn}_eps${eps}_s$s" --exp2 vdiag $pa --eps "$eps" --updates 3000 --seed "$s"; done
  done < <(progs chain3 chain5 tree3 tree7)
done

for s in 0 1 2; do
  # P4: router, writer, MoE without an oracle
  while read -r pn pa; do
    for V in goal bn2 endtd; do for sc in phi vmax; do
      job "learn_router_${pn}_${V}-${sc}_s$s" --exp2 router $pa --V "$V" --score "$sc" --updates 1500 --seed "$s"
    done; done
  done < <(progs chain3 tree3)
  for V in goal bn2 endtd; do for w in vmax phid phi; do
    job "learn_write_tree3_${V}-${w}_s$s" --exp2 write $PROG_tree3 --curriculum 0 --V "$V" --write_score "$w" --updates 2000 --seed "$s"
  done; done
  # tree7: Shapley over 9 cells for every cell is heavy: the main arms only, smaller batches
  for V in goal bn2 endtd; do
    job "learn_write_tree7_${V}-vmax_s$s" --exp2 write $PROG_tree7 --curriculum 0 --V "$V" --write_score vmax --updates 2000 --seed "$s"
  done
  for V in goal bn2; do
    job "learn_write_tree7_${V}-phid_s$s" --exp2 write $PROG_tree7 --curriculum 0 --V "$V" --write_score phid --batch 128 --updates 1000 --seed "$s"
  done
  for E in 1 4 16; do for V in goal bn2; do for sc in phi vmax; do
    job "learn_moe_ops8_E${E}_${V}-${sc}_s$s" --exp2 moe $PROG_chain3 --ops 8 --experts "$E" --V "$V" --score "$sc" --updates 4000 --seed "$s"
  done; done; done
done

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" cells2.py --summary "$OUT" > "$OUT/summary.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary.txt" | tee -a "$QUEUE"
