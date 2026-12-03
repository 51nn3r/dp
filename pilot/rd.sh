#!/usr/bin/env bash
# 2026-12-02 queues of the recursive Dreamer (rdreamer.py, NOTES_rdreamer.md), three tiers:
#   small  hypothesis checks: one component each, short runs (72 jobs)
#   mid    variations of the architecture (the author's and mine), dreamer arm (72 jobs)
#   main   the main architecture and the author's pure variant (--author 1: the Dreamer decides alone) against the
#          same system trained by the ordinary end error and against an ordinary
#          transformer of about the same size; full-length tasks (only the final answer is known) and tasks with the
#          length curriculum; 3 seeds (96 jobs)
#   mkdir -p runs/exp12_recursive_dreamer && nohup ./rd.sh --tier main --gpu 0 > runs/exp12_recursive_dreamer/main_comparison.out 2>&1 &
#   ./rd.sh --tier small --gpu 1 --dry      prints the queue and the number of jobs, runs nothing
#   --slots N: runs at once per card (default 8)
# Experiment 12 (the 12th result folder of this pilot): runs/exp12_recursive_dreamer/ with README.txt and one folder
# per tier: small_hypotheses/, mid_variations/, main_comparison/. A job whose result exists is skipped. In a tier
# folder: queue.txt, NAME.json, .log, .out; tables: python3 rdreamer.py --summary FOLDER (also at the end).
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
if ! [[ "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]] || ! [[ "$SLOTS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$TIER" =~ ^(small|mid|main)$ ]]; then
  echo "usage: $0 --tier small|mid|main --gpu N[,M...] [--slots K] [--dry]"; exit 2
fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
EXP=runs/exp12_recursive_dreamer
case "$TIER" in
  small) OUT=$EXP/small_hypotheses ;;
  mid) OUT=$EXP/mid_variations ;;
  main) OUT=$EXP/main_comparison ;;
esac
mkdir -p -m 700 runs "$EXP" "$OUT"
if [ ! -e "$EXP/README.txt" ]; then cat > "$EXP/README.txt" << 'TXT'
Experiment 12: the recursive Dreamer (the author's architecture), 2026-12-02. Code: rdreamer.py; queues: rd.sh.
Design, hypotheses and criteria: NOTES_rdreamer.md (Russian: NOTES_rdreamer_ru.md).
Folders:
  small_hypotheses/  one hypothesis per component (H1-H7), short runs, 2 seeds
  mid_variations/    the Dreamer with one thing changed (the author's variants and mine), 2 seeds
  main_comparison/   the Dreamer vs the same system trained by the ordinary end error vs an ordinary transformer, 3 seeds
In each: NAME.log (progress, tests), NAME.json (config and results), NAME.out (console), queue.txt, summary_rd.txt
(tables: python3 rdreamer.py --summary FOLDER). Names: rd_TASK_ARM_sSEED; tasks c3f t3f c5f t7f = chain3 tree3
chain5 tree7 at full length only (only the final answer is known), c5c t3c c8c t7c = with the length curriculum.
Number: the 12th result folder of dp/pilot (before it: refine_old, refine, kk, kk2, cells, cells2-6, dreamer).
TXT
fi
if [ ! -e "$EXP/README_ru.txt" ]; then cat > "$EXP/README_ru.txt" << 'TXT'
Эксперимент 12: рекурсивный Dreamer (архитектура автора), 2026-12-02. Код: rdreamer.py; очереди: rd.sh.
Устройство, гипотезы и критерии: NOTES_rdreamer_ru.md (английский: NOTES_rdreamer.md).
Папки:
  small_hypotheses/  по гипотезе на компонент (H1-H7), короткие прогоны, 2 зерна
  mid_variations/    Dreamer с одним изменением (варианты автора и мои), 2 зерна
  main_comparison/   Dreamer против той же системы с обычной ошибкой с конца и против обычного трансформера, 3 зерна
В каждой: ИМЯ.log (ход, тесты), ИМЯ.json (настройки и результаты), ИМЯ.out (консоль), queue.txt, summary_rd.txt
(таблицы: python3 rdreamer.py --summary ПАПКА). Имена: rd_ЗАДАЧА_ВАРИАНТ_sЗЕРНО; задачи c3f t3f c5f t7f = chain3 tree3
chain5 tree7 только полной длины (известен лишь итоговый ответ), c5c t3c c8c t7c = по нарастающей длине.
Номер: 12-я папка результатов dp/pilot (до неё: refine_old, refine, kk, kk2, cells, cells2-6, dreamer).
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

task() {   # task NAME [UPDATES] -> the task's arguments; f = full length only (only the final answer is known),
           # c = the length curriculum (shorter tasks answer the earlier nodes)
  local u=${2:-}
  case "$1" in
    c3f) echo "--program chain --nodes 3 --S 3 --curriculum 0 --updates ${u:-3000} --eval_every 100" ;;
    t3f) echo "--program tree --nodes 3 --S 3 --curriculum 0 --updates ${u:-3000} --eval_every 100" ;;
    c5f) echo "--program chain --nodes 5 --S 5 --curriculum 0 --updates ${u:-6000} --eval_every 200" ;;
    t7f) echo "--program tree --nodes 7 --S 7 --curriculum 0 --updates ${u:-8000} --eval_every 200" ;;
    c5c) echo "--program chain --nodes 5 --S 5 --curriculum 1 --updates ${u:-6000} --eval_every 200" ;;
    t3c) echo "--program tree --nodes 3 --S 3 --curriculum 1 --updates ${u:-4000} --eval_every 100" ;;
    c8c) echo "--program chain --nodes 8 --S 8 --curriculum 1 --updates ${u:-10000} --eval_every 250" ;;
    t7c) echo "--program tree --nodes 7 --S 7 --curriculum 1 --updates ${u:-10000} --eval_every 250" ;;
  esac
}

updates() {   # the task's default number of updates
  task "$1" | sed -E 's/.*--updates ([0-9]+).*/\1/'
}

if [ "$TIER" = small ]; then
  # H1 oracle (teacher forcing: can the step-local teaching learn at all), H2 root (only the last step, locally),
  # H3 exhaustive (the ceiling of the scheme), H4 world model with the new inputs vs the old ones, H5 top-k of the
  # ordinary training, H6 Dreamer vs random proposals, H7 pruning; plain = the ordinary transformer's level.
  for s in 0 1; do
    for tn in c3f t3f c5c; do
      if [ "$tn" = c5c ]; then u=3000; else u=2000; fi
      T=$(task "$tn" "$u")
      job "rd_${tn}_dreamer_s$s" $T --arm dreamer --seed "$s"
      job "rd_${tn}_dreamer_author_s$s" $T --arm dreamer --author 1 --seed "$s"
      job "rd_${tn}_oracle_s$s" $T --arm oracle --seed "$s"
      job "rd_${tn}_root_s$s" $T --arm root --seed "$s"
      job "rd_${tn}_random_s$s" $T --arm random --seed "$s"
      job "rd_${tn}_dreamer_wmold_s$s" $T --arm dreamer --wm_obs old --seed "$s"
      job "rd_${tn}_dreamer_noprune_s$s" $T --arm dreamer --prune 0 --seed "$s"
      for k in 1 2 3; do job "rd_${tn}_backprop_k${k}_s$s" $T --arm backprop --topk "$k" --seed "$s"; done
      job "rd_${tn}_plain_s$s" $T --arm plain --seed "$s"
      job "rd_${tn}_exhaustive_s$s" $T --arm exhaustive --seed "$s"
    done
  done
fi

if [ "$TIER" = mid ]; then
  # the author's variations: teaching through the segment (the earlier 'all'), digging only back / only forward (the
  # author's option 1), groups revisited (option 2), both parts taught; mine: depth, proposals per segment, prices,
  # model-free actor, no lookahead, top-k of the Dreamer's system
  for s in 0 1; do
    for tn in c3f t3c; do
      T=$(task "$tn")
      job "rd_${tn}_v_teachchain_s$s" $T --arm dreamer --teach chain --seed "$s"
      job "rd_${tn}_v_digleft_s$s" $T --arm dreamer --dig left --seed "$s"
      job "rd_${tn}_v_digright_s$s" $T --arm dreamer --dig right --seed "$s"
      job "rd_${tn}_v_group_s$s" $T --arm dreamer --group 4096 --rounds 4 --seed "$s"
      job "rd_${tn}_v_aspectboth_s$s" $T --arm dreamer --aspect both --seed "$s"
      job "rd_${tn}_v_depth1_s$s" $T --arm dreamer --depth 1 --seed "$s"
      job "rd_${tn}_v_depth5_s$s" $T --arm dreamer --depth 5 --seed "$s"
      job "rd_${tn}_v_M1_s$s" $T --arm dreamer --M 1 --seed "$s"
      job "rd_${tn}_v_M8_s$s" $T --arm dreamer --M 8 --seed "$s"
      job "rd_${tn}_v_lam0.5_s$s" $T --arm dreamer --lam 0.5 --seed "$s"
      job "rd_${tn}_v_lam2_s$s" $T --arm dreamer --lam 2 --seed "$s"
      job "rd_${tn}_v_coll2_s$s" $T --arm dreamer --collateral 2 --seed "$s"
      job "rd_${tn}_v_cut0.1_s$s" $T --arm dreamer --cut_cost 0.1 --seed "$s"
      job "rd_${tn}_v_actorreal_s$s" $T --arm dreamer --actor_real 1 --seed "$s"
      job "rd_${tn}_v_modelfree_s$s" $T --arm dreamer --actor_real 1 --imagine 0 --lookahead 0 --seed "$s"
      job "rd_${tn}_v_nolookahead_s$s" $T --arm dreamer --lookahead 0 --seed "$s"
      job "rd_${tn}_v_topk1_s$s" $T --arm dreamer --topk 1 --seed "$s"
      job "rd_${tn}_v_topk3_s$s" $T --arm dreamer --topk 3 --seed "$s"
    done
  done
fi

if [ "$TIER" = main ]; then
  # the main architecture vs the ordinary training of the same system and vs an ordinary transformer; the references
  # run 3x the updates, so they can be compared at the same data and at about the same time (their curves)
  for s in 0 1 2; do
    for tn in c3f t3f c5f c5c t3c t7f c8c t7c; do
      u=$(updates "$tn")
      job "rd_${tn}_dreamer_s$s" $(task "$tn") --arm dreamer --seed "$s"
      job "rd_${tn}_dreamer_author_s$s" $(task "$tn") --arm dreamer --author 1 --seed "$s"
      job "rd_${tn}_backprop_s$s" $(task "$tn" $((3 * u))) --arm backprop --seed "$s"
      job "rd_${tn}_plain_s$s" $(task "$tn" $((3 * u))) --arm plain --seed "$s"
    done
  done
fi

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" rdreamer.py --summary "$OUT" > "$OUT/summary_rd.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_rd.txt" | tee -a "$QUEUE"
