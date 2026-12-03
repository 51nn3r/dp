#!/usr/bin/env bash
# 2026-12-02 experiment 15: the weighted-runs fix (exp 14) with what exp 14 showed missing (NOTES_exp15.md): tasks where
# nothing can be guessed without the chain (a random Latin square per position) and no collapse of the runs (the
# middle steps learn with centred weights; a uniform share in the proposal; REINFORCE with an entropy bonus).
#   mkdir -p runs/exp15_latin && nohup ./rd3.sh --tier main --gpu 0 > runs/exp15_latin/main_comparison.out 2>&1 &
#   nohup ./rd3.sh --tier small --gpu 1 --slots 4 > runs/exp15_latin/small_checks.out 2>&1 &
#   ./rd3.sh --tier small --gpu 1 --dry      prints the queue and the number of jobs, runs nothing
# Folders: runs/exp15_latin/{main_comparison, small_checks} (README.txt); a job whose result exists is skipped;
# tables: python3 rdreamer.py --summary FOLDER (also at the end).
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=8; TIER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --slots) SLOTS=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --tier) TIER=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
if ! [[ "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]] || ! [[ "$SLOTS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$TIER" =~ ^(small|main)$ ]]; then
  echo "usage: $0 --tier small|main --gpu N[,M...] [--slots K] [--dry]"; exit 2
fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
EXP=runs/exp15_latin
case "$TIER" in
  small) OUT=$EXP/small_checks ;;
  main) OUT=$EXP/main_comparison ;;
esac
mkdir -p -m 700 runs "$EXP" "$OUT"
if [ ! -e "$EXP/README.txt" ]; then cat > "$EXP/README.txt" << 'TXT'
Experiment 15: the weighted-runs fix on tasks where only the chain can give the answer (2026-12-02). Code: rdreamer.py;
queue: rd3.sh; why and what: NOTES_exp15.md (Russian: NOTES_exp15_ru.md).
Folders: main_comparison/ (all methods, 3 seeds), small_checks/ (what each anti-collapse part does; runs per task; how
the Dreamer's proposal learns; 2 seeds). In each: NAME.log, NAME.json, NAME.out, queue.txt, summary_rd.txt.
Names rd_TASK_ARM_sSEED. Tasks: l3, l5 = chains of 3 / 5 random Latin squares (a different hidden function per step),
each step sees only the cells and its next input; guessing without the chain gives 1/7.
Arms: dreamer_em (weighted runs with the Dreamer's proposal), em (the same, the system as proposal), reinforce (reward
only), backprop (gradient through the chain), root (last step only), oracle (true values), plain (a transformer).
TXT
fi
if [ ! -e "$EXP/README_ru.txt" ]; then cat > "$EXP/README_ru.txt" << 'TXT'
Эксперимент 15: исправление взвешенными прогонами на задачах, где ответ даёт только цепочка (2026-12-02). Код:
rdreamer.py; очередь: rd3.sh; зачем и что: NOTES_exp15_ru.md.
Папки: main_comparison/ (все методы, 3 зерна), small_checks/ (что даёт каждая часть защиты от схлопывания; число
прогонов на задачу; как учится предложение Dreamer; 2 зерна). В каждой: ИМЯ.log, ИМЯ.json, ИМЯ.out, queue.txt,
summary_rd.txt. Имена rd_ЗАДАЧА_ВАРИАНТ_sЗЕРНО. Задачи: l3, l5 = цепочки из 3 / 5 случайных латинских квадратов (у
каждого шага своя скрытая функция), шаг видит только ячейки и свой следующий вход; без цепочки угадывается 1/7.
Варианты: dreamer_em (взвешенные прогоны с предложением Dreamer), em (то же, предложение = система), reinforce (только
награда), backprop (градиент через цепочку), root (только последний шаг), oracle (истинные значения), plain (трансформер).
TXT
fi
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
  if [ $DRY -eq 1 ]; then echo "start $name: $PY rdreamer.py $*"; return; fi
  pick_card
  echo "$(date '+%F %T') start $name on card $CARD: $PY rdreamer.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" rdreamer.py --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1 < /dev/null
    echo "$(date '+%F %T') end $name, exit $?" | tee -a "$QUEUE"
  ) &
  PIDS[$CARD]="${PIDS[$CARD]:-} $!"
}

task() {   # task NAME -> arguments: chains of random Latin squares, hidden, each step sees the cells and its next input
  case "$1" in
    l3) echo "--program chain --nodes 3 --S 3 --ops 3 --ops_mode latin --hide_ops 1 --view stream --curriculum 0 --updates 3000 --eval_every 100 --dep 1" ;;
    l5) echo "--program chain --nodes 5 --S 3 --ops 5 --ops_mode latin --hide_ops 1 --view stream --curriculum 0 --updates 6000 --eval_every 200 --dep 1" ;;
  esac
}
FIX="--center 1 --eps_em 0.1"        # the anti-collapse parts for the weighted runs
RLFIX="--rl_ent 0.01"                # REINFORCE's entropy bonus

if [ "$TIER" = main ]; then
  for s in 0 1 2; do
    for tn in l3 l5; do
      T=$(task "$tn")
      job "rd_${tn}_dreamer_em_s$s" $T --arm dreamer --em 1 $FIX --seed "$s"
      job "rd_${tn}_em_s$s" $T --arm em $FIX --seed "$s"
      job "rd_${tn}_reinforce_s$s" $T --arm reinforce $RLFIX --seed "$s"
      job "rd_${tn}_backprop_s$s" $T --arm backprop --seed "$s"
      job "rd_${tn}_root_s$s" $T --arm root --seed "$s"
      job "rd_${tn}_oracle_s$s" $T --arm oracle --seed "$s"
      job "rd_${tn}_plain_s$s" $T --arm plain --seed "$s"
    done
  done
fi

if [ "$TIER" = small ]; then
  for s in 0 1; do
    T=$(task l3)                     # what each anti-collapse part does
    job "rd_l3_em_nofix_s$s" $T --arm em --seed "$s"
    job "rd_l3_em_center_only_s$s" $T --arm em --center 1 --seed "$s"
    job "rd_l3_em_eps_only_s$s" $T --arm em --eps_em 0.1 --seed "$s"
    job "rd_l3_dreamer_em_nofix_s$s" $T --arm dreamer --em 1 --seed "$s"
    job "rd_l3_reinforce_noent_s$s" $T --arm reinforce --seed "$s"
    T=$(task l5)                     # runs per task; how the Dreamer's proposal learns
    for k in 4 16 32; do job "rd_l5_em_K${k}_s$s" $T --arm em $FIX --K_em "$k" --seed "$s"; done
    job "rd_l5_dreamer_em_K16_s$s" $T --arm dreamer --em 1 $FIX --K_em 16 --seed "$s"
    job "rd_l5_dreamer_em_wake_s$s" $T --arm dreamer --em 1 $FIX --qlearn wake --seed "$s"
    job "rd_l5_dreamer_em_sleep_s$s" $T --arm dreamer --em 1 $FIX --qlearn sleep --seed "$s"
    job "rd_l5_reinforce_K16_s$s" $T --arm reinforce $RLFIX --K_em 16 --seed "$s"
  done
fi

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" rdreamer.py --summary "$OUT" > "$OUT/summary_rd.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_rd.txt" | tee -a "$QUEUE"
