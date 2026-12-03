#!/usr/bin/env bash
# 2026-12-02 queue: cells part 6 = part 5 after the fixes of the no-hint system (NOTES_cells5.md, part 6): the critic
# first (a new length is learned once V predicts it), V blind to the clock, the system blind to the steps left and
# to which ops are asked (its step input does not change when a node is added), mixed lengths, rows without signal
# give no update, the writer scored with the value imagined (marg).
# First nocheat.py (registers without hints), then pgame.py (unchanged: credit for parts chosen at once).
#   mkdir -p runs/cells6 && nohup ./cells6.sh --gpu 0,1 > runs/cells6/all.out 2>&1 &
#   ./cells6.sh --gpu 0 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# A job whose result exists is skipped. Queue: runs/cells2/queue.txt; results: runs/cells2/NAME.json, .log;
# tables: python3 pgame.py --summary runs/cells6; python3 nocheat.py --summary runs/cells6 (also at the end).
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
OUT=runs/cells6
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
ncx() {   # ncx SUFFIX PROG NODES S UPDATES SEED V [args]: V trained by mc, a variant named by SUFFIX
  local suf=$1 prog=$2 nodes=$3 S=$4 upd=$5 s=$6 V=$7; shift 7
  job "nc_${prog}${nodes}_S${S}_${V}_mc_${suf}_s$s" nocheat.py --program "$prog" --nodes "$nodes" --S "$S" --V "$V" \
      --vtrain mc --updates "$upd" --seed "$s" "$@"
}
core() {   # B1 B3 B4: as many work cells as nodes; V the same model with every V training, V separate with mc
  for vt in mc mc-br mc-lam mc-ens; do
    nc chain 3 3 5000 "$1" same "$vt"
    nc chain 5 5 8000 "$1" same "$vt"
    nc tree 3 3 5000 "$1" same "$vt"
  done
  nc chain 3 3 5000 "$1" sep mc
  nc chain 5 5 8000 "$1" sep mc
  nc tree 3 3 5000 "$1" sep mc
}
parts() {   # S5: the credit of a step's parts: cf (other part as played) and Shapley against marg (core, B2)
  for cr in cf shap; do
    ncx "$cr" chain 3 3 5000 "$1" same --credit "$cr"
    ncx "$cr" chain 5 5 8000 "$1" same --credit "$cr"
    ncx "$cr" chain 5 2 8000 "$1" same --credit "$cr"
  done
}
budget() {   # D5: only a share of episodes checked; the rest dropped or used as imagined episodes
  for f in 0.25 0.1; do for u in drop imagine; do
    ncx "check${f}-${u}" chain 5 5 8000 "$1" same --check_frac "$f" --unlabeled "$u"
  done; done
}
cells() {   # B2: fewer work cells (S = 1: every step erases the previous result)
  nc chain 3 1 5000 "$1" same mc
  nc chain 5 1 8000 "$1" same mc
  nc chain 5 2 8000 "$1" same mc
}
fixes() {   # F: each fix of part 6 switched off alone (seed 0), and all of them (seeds 0-2)
  ncx "clock" chain 5 5 8000 0 same --v_clock 1
  ncx "actrem" chain 5 5 8000 0 same --act_rem 1
  ncx "flags" chain 5 5 8000 0 same --act_flags 1
  ncx "allops" chain 5 5 8000 0 same --act_ops all
  ncx "nomix" chain 5 5 8000 0 same --mix 0
  ncx "soft" chain 5 5 8000 0 same --flat soft
  ncx "nogate" chain 5 5 8000 0 same --gate 0
  ncx "nofreeze" chain 5 5 8000 0 same --gate_freeze 0
  ncx "sharegrad" chain 5 5 8000 0 same --v_share_grad 1 --v_private 0
  ncx "old" chain 3 3 5000 0 same $OLD
  for s in 0 1 2; do ncx "old" chain 5 5 8000 "$s" same $OLD; done
}
OLD="--credit cf --v_clock 1 --act_rem 1 --act_flags 1 --act_ops all --flat soft --mix 0 --gate 0 --v_share_grad 1 --v_private 0"
# practical part first: everything without hints; the most telling jobs of every seed come first
for s in 0 1 2; do core "$s"; parts "$s"; budget "$s"; cells "$s"; done
fixes
for s in 0 1 2; do
  job "nc_chain5_S5_same_mc-nobellman_s$s" nocheat.py --program chain --nodes 5 --S 5 --V same --vtrain mc --bellman 0 --updates 8000 --seed "$s"
  nc tree 7 7 8000 "$s" same mc
  job "nc_chain3_S3_rl_s$s" nocheat.py --program chain --nodes 3 --S 3 --arm rl --updates 5000 --seed "$s"
  job "nc_chain5_S5_rl_s$s" nocheat.py --program chain --nodes 5 --S 5 --arm rl --updates 8000 --seed "$s"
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
