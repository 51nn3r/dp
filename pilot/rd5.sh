#!/usr/bin/env bash
# 2026-12-02 experiment 17: learning WHERE to store intermediate results (NOTES_exp17.md). Trees with as few cells as the
# program needs, a step sees only its own inputs and the cells, length curriculum (the values are learnable); a random
# writer destroys a value still needed (tree7 with 4 or 5 cells: every seed; tree3 with 2 cells: seeds 0 2 3 4 7 at
# d 128), and ordinary training never trains the writer (a discrete choice, no gradient).
#   mkdir -p runs/exp17_writer && nohup ./rd5.sh --tier main --gpu 0,1 > runs/exp17_writer/main_comparison.out 2>&1 &
#   ./rd5.sh --tier main --gpu 0,1 --dry      prints the queue and the number of jobs, runs nothing
#   --slots K: jobs at once per card (default 5); --heavy H: of them with many runs per task (em, dreamer --em 1,
#   reinforce: ~5-6 GB each; default 3; 8 jobs per card ran out of memory on a 24 GB card). Jobs are counted on each
#   card from the running processes, so a restart counts the jobs still running from before and never starts a job
#   that is already running; a job without a result (crashed, stopped) runs again.
set -u
cd "$(dirname "$0")"
GPU=""; DRY=0; SLOTS=5; HEAVY=3; TIER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --slots) SLOTS=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --heavy) HEAVY=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --tier) TIER=${2:-}; shift; if [ $# -gt 0 ]; then shift; fi ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
if ! [[ "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]] || ! [[ "$SLOTS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$HEAVY" =~ ^[1-9][0-9]*$ ]] || ! [[ "$TIER" =~ ^(small|main)$ ]]; then
  echo "usage: $0 --tier small|main --gpu N[,M...] [--slots K] [--heavy H] [--dry]"; exit 2
fi
PY=python3
for v in ../venv ../sleepwalker/venv; do
  if [ -x "$v/bin/python3" ]; then PY=$v/bin/python3; break; fi
done
export TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
EXP=runs/exp17_writer
case "$TIER" in
  main) OUT=$EXP/main_comparison ;;
  *) echo "only --tier main"; exit 2 ;;
esac
mkdir -p -m 700 runs "$EXP" "$OUT"
if [ ! -e "$EXP/README.txt" ]; then cat > "$EXP/README.txt" << 'TXT'
Experiment 17: learning where to store intermediate results (2026-12-02). Code: rdreamer.py; queue: rd5.sh; why:
NOTES_exp17.md (Russian: _ru). Folder main_comparison/: NAME.log, NAME.json, NAME.out, queue.txt, summary_rd.txt.
Tasks: t3s2 = tree3 with 2 cells (6 seeds; a random writer destroys a needed value in seeds 0 2 3 4), t7s4 / t7s5 =
tree7 with 4 / 5 cells (every seed's writer destroys one); a step sees only its own inputs and the cells; length
curriculum. Arms: backprop (never trains the writer), backprop_wrl (the writer by REINFORCE, the rest by gradient),
root (last step only), oracle (true values, writer untrained), reinforce (reward only, no gradient anywhere),
em and dreamer_em (weighted runs; they also teach the writer); em_ucell and dreamer_em_ucell: the same with the cell
choices weighed against a uniform prior, not the system's own writer (--cell_prior uniform; added after the local
runs: a writer that settled on a bad cell vetoed the runs that wrote elsewhere). Metric needed_value_overwritten.
TXT
fi
if [ ! -e "$EXP/README_ru.txt" ]; then cat > "$EXP/README_ru.txt" << 'TXT'
Эксперимент 17: научиться, куда класть промежуточные результаты (2026-12-02). Код: rdreamer.py; очередь: rd5.sh;
зачем: NOTES_exp17_ru.md. Папка main_comparison/: ИМЯ.log, ИМЯ.json, ИМЯ.out, queue.txt, summary_rd.txt.
Задачи: t3s2 = дерево из 3 узлов с 2 ячейками (6 зёрен; случайный писатель затирает нужное значение в зёрнах 0 2 3 4),
t7s4 / t7s5 = дерево из 7 узлов с 4 / 5 ячейками (затирает при любом зерне); шаг видит только свои входы и ячейки;
нарастающая длина. Варианты: backprop (писателя не учит никогда), backprop_wrl (писатель по REINFORCE, остальное
градиентом), root (только последний шаг), oracle (истинные значения, писатель не учится), reinforce (только награда,
градиента нет нигде), em и dreamer_em (взвешенные прогоны; учат и писателя); em_ucell и dreamer_em_ucell: то же, но
выбор ячейки взвешивается против равномерного априорного, а не против писателя самой системы (--cell_prior uniform;
добавлено после локальных прогонов: писатель, уже выбравший плохую ячейку, гасил прогоны, писавшие в другие).
Метрика needed_value_overwritten.
TXT
fi
QUEUE=$OUT/queue.txt
IFS=, read -ra CARDS <<< "$GPU"
CARD=""; COUNT=0

is_heavy() { [[ "$1" == *"--arm em "* || "$1" == *"--em 1 "* || "$1" == *"--arm reinforce "* ]]; }

running_on() {   # running_on CARD -> "ALL HEAVY": rdreamer jobs on that card now (also those started before a restart)
  local n=0 h=0 pid
  for pid in $(pgrep -f "rdreamer.py --name "); do
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$1"; then
      n=$((n + 1))
      if is_heavy "$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)"; then h=$((h + 1)); fi
    fi
  done
  echo "$n $h"
}

pick_card() {   # pick_card HEAVY(0|1)
  local c n h
  while true; do
    for c in "${CARDS[@]}"; do
      read -r n h <<< "$(running_on "$c")"
      if [ "$n" -lt "$SLOTS" ] && { [ "$1" -eq 0 ] || [ "$h" -lt "$HEAVY" ]; }; then CARD=$c; return; fi
    done
    sleep 10
  done
}

job() {   # job NAME ARGS...
  local name=$1; shift
  COUNT=$((COUNT + 1))
  if [ -e "$OUT/$name.json" ]; then echo "$(date '+%F %T') skip $name: its result exists" | tee -a "$QUEUE"; return; fi
  if pgrep -f -- "rdreamer.py --name $name " > /dev/null; then
    echo "$(date '+%F %T') skip $name: it is running (started before)" | tee -a "$QUEUE"; return
  fi
  if [ $DRY -eq 1 ]; then echo "start $name: $PY rdreamer.py $*"; return; fi
  if is_heavy "$* "; then pick_card 1; else pick_card 0; fi
  echo "$(date '+%F %T') start $name on card $CARD: $PY rdreamer.py $*" | tee -a "$QUEUE"
  if [ -e "$OUT/$name.log" ]; then mv "$OUT/$name.log" "$OUT/$name.log.stopped"; fi
  (
    CUDA_VISIBLE_DEVICES=$CARD "$PY" rdreamer.py --name "$name" "$@" --device cuda:0 --out "$OUT" > "$OUT/$name.out" 2>&1 < /dev/null
    rc=$?
    echo "$(date '+%F %T') end $name, exit $rc" | tee -a "$QUEUE"
  ) &
  sleep 2                             # let the job appear among the processes before the next card count
}

task() {   # task NAME -> arguments
  case "$1" in
    t3s2) echo "--program tree --nodes 3 --S 2 --view own --curriculum 1 --updates 3000 --eval_every 100 --dep 1" ;;
    t7s4) echo "--program tree --nodes 7 --S 4 --view own --curriculum 1 --updates 8000 --eval_every 200 --dep 1" ;;
    t7s5) echo "--program tree --nodes 7 --S 5 --view own --curriculum 1 --updates 8000 --eval_every 200 --dep 1" ;;
  esac
}
FIX="--center 1 --eps_em 0.1"

arms() {   # arms TASK SEED
  local T; T=$(task "$1")
  job "rd_$1_em_s$2" $T --arm em $FIX --seed "$2"
  job "rd_$1_dreamer_em_s$2" $T --arm dreamer --em 1 $FIX --seed "$2"
  job "rd_$1_em_ucell_s$2" $T --arm em $FIX --cell_prior uniform --seed "$2"
  job "rd_$1_dreamer_em_ucell_s$2" $T --arm dreamer --em 1 $FIX --cell_prior uniform --seed "$2"
  job "rd_$1_backprop_s$2" $T --arm backprop --seed "$2"
  job "rd_$1_backprop_wrl_s$2" $T --arm backprop --writer_rl 1 --rl_ent 0.01 --seed "$2"
  job "rd_$1_reinforce_s$2" $T --arm reinforce --rl_ent 0.01 --seed "$2"
  job "rd_$1_root_s$2" $T --arm root --seed "$2"
  job "rd_$1_oracle_s$2" $T --arm oracle --seed "$2"
}

if [ "$TIER" = main ]; then
  for s in 0 1 2; do arms t7s4 "$s"; done
  for s in 0 1 2; do                 # more exploration of the writer on the hard tree: a bigger uniform share, more runs
    T=$(task t7s4)
    job "rd_t7s4_em_eps0.3_s$s" $T --arm em --center 1 --eps_em 0.3 --seed "$s"
    job "rd_t7s4_em_K16_s$s" $T --arm em --center 1 --eps_em 0.1 --K_em 16 --seed "$s"
    job "rd_t7s4_dreamer_em_eps0.3_s$s" $T --arm dreamer --em 1 --center 1 --eps_em 0.3 --seed "$s"
  done
  for s in 0 1 2 3 4 5; do arms t3s2 "$s"; done
  for s in 0 1 2; do arms t7s5 "$s"; done
fi

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" rdreamer.py --summary "$OUT" > "$OUT/summary_rd.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_rd.txt" | tee -a "$QUEUE"
