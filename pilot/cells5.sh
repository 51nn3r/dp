#!/usr/bin/env bash
# 2026-12-01 queue: cells part 5 (NOTES_cells5.md). First nocheat.py (registers without the program graph, cell
# tags or an oracle writer; how to make V right: branching, imagination, ensembles; V the same model), then
# pgame.py (credit for parts chosen at once: Shapley vs the others fixed / drawn; exact, imagined or noisy critic).
#   mkdir -p runs/cells5 && nohup ./cells5.sh --gpu 0,1 > runs/cells5/all.out 2>&1 &
#   ./cells5.sh --gpu 0 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# A job whose result exists is skipped. Queue: runs/cells2/queue.txt; results: runs/cells2/NAME.json, .log;
# tables: python3 pgame.py --summary runs/cells5; python3 nocheat.py --summary runs/cells5 (also at the end).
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
OUT=runs/cells5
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


# ---------------------------------------------------------------- nocheat: registers without hints
nc() {   # nc PROG NODES S UPDATES SEED V VTRAIN [extra args]
  local prog=$1 nodes=$2 S=$3 upd=$4 s=$5 V=$6 vt=$7; shift 7
  job "nc_${prog}${nodes}_S${S}_${V}_${vt}_s$s" nocheat.py --program "$prog" --nodes "$nodes" --S "$S" --V "$V" \
      --vtrain "$vt" --updates "$upd" --seed "$s" "$@"
}
VT="mc mc-br mc-lam mc-ens"
core() {   # core SEED: B1 B3 B4 with as many work cells as nodes
  for V in sep same; do for vt in $VT; do
    nc chain 3 3 6000 "$1" "$V" "$vt"
    nc chain 5 5 10000 "$1" "$V" "$vt"
    nc tree 3 3 6000 "$1" "$V" "$vt"
  done; done
}
ncx() {   # ncx SUFFIX PROG NODES S UPDATES SEED V [args]: V trained by mc, a variant named by SUFFIX
  local suf=$1 prog=$2 nodes=$3 S=$4 upd=$5 s=$6 V=$7; shift 7
  job "nc_${prog}${nodes}_S${S}_${V}_mc_${suf}_s$s" nocheat.py --program "$prog" --nodes "$nodes" --S "$S" --V "$V" \
      --vtrain mc --updates "$upd" --seed "$s" "$@"
}
parts() {   # S5 SEED: Shapley over the parts of a step (value, cell) and the imagined other part, against cf (core, B2)
  for cr in marg shap; do
    ncx "$cr" chain 3 3 6000 "$1" same --credit "$cr"
    ncx "$cr" chain 5 5 10000 "$1" same --credit "$cr"
    ncx "$cr" tree 3 3 6000 "$1" same --credit "$cr"
    ncx "$cr" chain 5 2 10000 "$1" same --credit "$cr"
    ncx "$cr" chain 5 2 10000 "$1" sep --credit "$cr"
  done
}
budget() {   # D5 SEED: only a share of episodes checked; the rest dropped or used as imagined episodes
  for f in 0.25 0.1; do for u in drop imagine; do
    ncx "check${f}-${u}" chain 3 3 6000 "$1" same --check_frac "$f" --unlabeled "$u"
    ncx "check${f}-${u}" chain 5 5 10000 "$1" same --check_frac "$f" --unlabeled "$u"
  done; done
}
# practical part first: everything without hints
for s in 0 1 2; do core "$s"; parts "$s"; budget "$s"; done
# B2: fewer work cells (S = 1: every step erases the previous result; S = 2: the previous result can be kept)
for s in 0 1 2; do
  for V in sep same; do
    nc chain 3 1 6000 "$s" "$V" mc
    nc chain 5 1 10000 "$s" "$V" mc
    nc chain 5 2 10000 "$s" "$V" mc
  done
done
# Bellman off; REINFORCE; tree7
for s in 0 1 2; do
  for V in sep same; do
    job "nc_chain5_S5_${V}_mc-nobellman_s$s" nocheat.py --program chain --nodes 5 --S 5 --V "$V" --vtrain mc --bellman 0 --updates 10000 --seed "$s"
    nc tree 7 7 10000 "$s" "$V" mc
  done
  job "nc_chain3_S3_rl_s$s" nocheat.py --program chain --nodes 3 --S 3 --arm rl --updates 6000 --seed "$s"
  job "nc_chain5_S5_rl_s$s" nocheat.py --program chain --nodes 5 --S 5 --arm rl --updates 10000 --seed "$s"
  job "nc_tree3_S3_rl_s$s" nocheat.py --program tree --nodes 3 --S 3 --arm rl --updates 6000 --seed "$s"
done

# ---------------------------------------------------------------- then the cheap theory side
# ---------------------------------------------------------------- pgame: parts chosen at once (5 seeds per job)
PG="--updates 2000 --batch 128 --seeds 5"
while read -r st m; do
  job "pg_${st}_m${m}_joint" pgame.py --struct "$st" --m "$m" --credit joint $PG
  job "pg_${st}_m${m}_cf" pgame.py --struct "$st" --m "$m" --credit cf $PG
  for cr in marg shap banz; do for cm in exact s4 s16 n0.5 n1; do
    job "pg_${st}_m${m}_${cr}_${cm}" pgame.py --struct "$st" --m "$m" --credit "$cr" --critic "$cm" $PG
  done; done
done <<'LIST'
g1 2
g1 4
g1 8
g2 2
g2 4
g2 8
g4 8
gm 4
gm 8
mix 4
mix 8
LIST
# the update rule of the cells experiments (cross-entropy towards range-normalised softmax targets)
while read -r st m; do
  job "pg_${st}_m${m}_cf_ce" pgame.py --struct "$st" --m "$m" --credit cf --update ce $PG
  for cr in marg shap banz; do for cm in exact s16; do
    job "pg_${st}_m${m}_${cr}_${cm}_ce" pgame.py --struct "$st" --m "$m" --credit "$cr" --critic "$cm" --update ce $PG
  done; done
done <<'LIST'
g1 8
g2 8
mix 8
LIST

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" pgame.py --summary "$OUT" > "$OUT/summary_pgame.out" 2>&1
"$PY" nocheat.py --summary "$OUT" > "$OUT/summary_nocheat.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_pgame.txt, $OUT/summary_nocheat.txt" | tee -a "$QUEUE"
