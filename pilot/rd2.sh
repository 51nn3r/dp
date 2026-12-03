#!/usr/bin/env bash
# 2026-12-02 experiment 14: the fix of the critique (CRITIQUE_rdreamer.md, NOTES_fixed_em.md): learn from many weighted
# runs instead of the single cheapest explanation, every step paying its own -log p; the Dreamer as the proposal of
# runs (learning from the weighted runs and from dreams). Tests where the chain is necessary and the steps differ.
#   mkdir -p runs/exp14_fixed_em && nohup ./rd2.sh --tier main --gpu 1 > runs/exp14_fixed_em/main_comparison.out 2>&1 &
#   ./rd2.sh --tier small --gpu 1 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# Folders: runs/exp14_fixed_em/{main_comparison, small_checks} (README.txt); a job whose result exists is skipped;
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
EXP=runs/exp14_fixed_em
case "$TIER" in
  small) OUT=$EXP/small_checks ;;
  main) OUT=$EXP/main_comparison ;;
esac
mkdir -p -m 700 runs "$EXP" "$OUT"
if [ ! -e "$EXP/README.txt" ]; then cat > "$EXP/README.txt" << 'TXT'
Experiment 14: the fixed recursive Dreamer (2026-12-02). Code: rdreamer.py; queue: rd2.sh. Why and what: CRITIQUE_rdreamer.md
and NOTES_fixed_em.md (Russian: *_ru.md).
Folders: main_comparison/ (the methods on tasks where the chain is necessary, 3 seeds), small_checks/ (runs per task,
how the Dreamer's proposal learns, 2 seeds). In each: NAME.log, NAME.json, NAME.out, queue.txt, summary_rd.txt.
Names rd_TASK_ARM_sSEED. Tasks: c3h, c5h = chains of 3 / 5 different hidden functions (each position its own table, ops
not shown), each step sees only the cells and its next input; c3f, t3f = the earlier full-length chain3 / tree3.
Arms: backprop (gradient through the chain), reinforce (reward only), em (many weighted runs, the system as proposal),
dreamer_em (the same with the Dreamer's proposal), root (last step only), oracle (true values), plain (a transformer).
TXT
fi
if [ ! -e "$EXP/README_ru.txt" ]; then cat > "$EXP/README_ru.txt" << 'TXT'
Эксперимент 14: исправленный рекурсивный Dreamer (2026-12-02). Код: rdreamer.py; очередь: rd2.sh. Зачем и что:
CRITIQUE_rdreamer_ru.md и NOTES_fixed_em_ru.md.
Папки: main_comparison/ (методы на задачах, где цепочка обязательна, 3 зерна), small_checks/ (число прогонов на задачу,
как учится предложение Dreamer, 2 зерна). В каждой: ИМЯ.log, ИМЯ.json, ИМЯ.out, queue.txt, summary_rd.txt.
Имена rd_ЗАДАЧА_ВАРИАНТ_sЗЕРНО. Задачи: c3h, c5h = цепочки из 3 / 5 разных скрытых функций (у каждой позиции своя таблица,
операции не показаны), шаг видит только ячейки и свой следующий вход; c3f, t3f = прежние chain3 / tree3 полной длины.
Варианты: backprop (градиент через цепочку), reinforce (только награда), em (много взвешенных прогонов, предложение =
сама система), dreamer_em (то же с предложением Dreamer), root (только последний шаг), oracle (истинные значения),
plain (трансформер).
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

task() {   # task NAME -> arguments; h = hidden different functions, stream view; f = the earlier full-length tasks
  case "$1" in
    c3h) echo "--program chain --nodes 3 --S 3 --ops 3 --ops_mode fixed --hide_ops 1 --view stream --curriculum 0 --updates 3000 --eval_every 100 --dep 1" ;;
    c5h) echo "--program chain --nodes 5 --S 3 --ops 5 --ops_mode fixed --hide_ops 1 --view stream --curriculum 0 --updates 6000 --eval_every 200 --dep 1" ;;
    c3f) echo "--program chain --nodes 3 --S 3 --curriculum 0 --updates 3000 --eval_every 100 --dep 1" ;;
    t3f) echo "--program tree --nodes 3 --S 3 --curriculum 0 --updates 3000 --eval_every 100 --dep 1" ;;
  esac
}

if [ "$TIER" = main ]; then
  for s in 0 1 2; do
    for tn in c3h c5h; do
      T=$(task "$tn")
      job "rd_${tn}_dreamer_em_s$s" $T --arm dreamer --em 1 --seed "$s"
      job "rd_${tn}_em_s$s" $T --arm em --seed "$s"
      job "rd_${tn}_reinforce_s$s" $T --arm reinforce --seed "$s"
      job "rd_${tn}_backprop_s$s" $T --arm backprop --seed "$s"
      job "rd_${tn}_root_s$s" $T --arm root --seed "$s"
      job "rd_${tn}_oracle_s$s" $T --arm oracle --seed "$s"
      job "rd_${tn}_plain_s$s" $T --arm plain --seed "$s"
    done
    for tn in c3f t3f; do
      T=$(task "$tn")
      job "rd_${tn}_dreamer_em_s$s" $T --arm dreamer --em 1 --seed "$s"
      job "rd_${tn}_em_s$s" $T --arm em --seed "$s"
      job "rd_${tn}_reinforce_s$s" $T --arm reinforce --seed "$s"
      job "rd_${tn}_backprop_s$s" $T --arm backprop --seed "$s"
    done
  done
fi

if [ "$TIER" = small ]; then
  for s in 0 1; do
    T=$(task c5h)
    for k in 4 16 32; do job "rd_c5h_em_K${k}_s$s" $T --arm em --K_em "$k" --seed "$s"; done
    job "rd_c5h_dreamer_em_K16_s$s" $T --arm dreamer --em 1 --K_em 16 --seed "$s"
    job "rd_c5h_dreamer_em_wake_s$s" $T --arm dreamer --em 1 --qlearn wake --seed "$s"
    job "rd_c5h_dreamer_em_sleep_s$s" $T --arm dreamer --em 1 --qlearn sleep --seed "$s"
    job "rd_c5h_reinforce_K16_s$s" $T --arm reinforce --K_em 16 --seed "$s"
  done
fi

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" rdreamer.py --summary "$OUT" > "$OUT/summary_rd.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_rd.txt" | tee -a "$QUEUE"
