#!/usr/bin/env bash
# 2026-12-02 experiment 16: the middle task (NOTES_exp16.md): chains of addition / subtraction mod 7, the op of each step
# visible, each step sees only the cells and its next input, full length; nothing can be guessed without the chain,
# but every right step helps. One cell vs three cells (does finding the right cell block learning?).
#   mkdir -p runs/exp16_addsub && nohup ./rd4.sh --tier main --gpu 0,1 > runs/exp16_addsub/main_comparison.out 2>&1 &
#   ./rd4.sh --tier main --gpu 0,1 --dry      prints the queue and the number of jobs, runs nothing
# Folder: runs/exp16_addsub/main_comparison (README.txt); a job whose result exists is skipped;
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
EXP=runs/exp16_addsub
case "$TIER" in
  main) OUT=$EXP/main_comparison ;;
  *) echo "only --tier main"; exit 2 ;;
esac
mkdir -p -m 700 runs "$EXP" "$OUT"
if [ ! -e "$EXP/README.txt" ]; then cat > "$EXP/README.txt" << 'TXT'
Experiment 16: the middle task (2026-12-02). Code: rdreamer.py; queue: rd4.sh; why: NOTES_exp16.md (Russian: _ru).
Folder main_comparison/: NAME.log, NAME.json, NAME.out, queue.txt, summary_rd.txt. Names rd_TASK_ARM_sSEED.
Tasks: as3s1, as3s3, as5s1, as5s3 = chains of 3 / 5 additions or subtractions mod 7 (the op of each step visible),
each step sees only the cells and its next input, full length; s1 = one cell, s3 = three cells. Guessing without the
chain gives 1/7. Arms: dreamer_em, em, reinforce, backprop, root, oracle, plain (as in exp 15).
TXT
fi
if [ ! -e "$EXP/README_ru.txt" ]; then cat > "$EXP/README_ru.txt" << 'TXT'
Эксперимент 16: «средняя» задача (2026-12-02). Код: rdreamer.py; очередь: rd4.sh; зачем: NOTES_exp16_ru.md.
Папка main_comparison/: ИМЯ.log, ИМЯ.json, ИМЯ.out, queue.txt, summary_rd.txt. Имена rd_ЗАДАЧА_ВАРИАНТ_sЗЕРНО.
Задачи: as3s1, as3s3, as5s1, as5s3 = цепочки из 3 / 5 сложений или вычитаний по модулю 7 (операция шага видна), шаг
видит только ячейки и свой следующий вход, полная длина; s1 = одна ячейка, s3 = три. Без цепочки угадывается 1/7.
Варианты: dreamer_em, em, reinforce, backprop, root, oracle, plain (как в эксп. 15).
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

task() {   # task NAME -> arguments: add / sub chains, op visible, stream view, full length; s1 / s3 = cells
  case "$1" in
    as3s1) echo "--program chain --nodes 3 --S 1 --ops 2 --view stream --curriculum 0 --updates 3000 --eval_every 100 --dep 1" ;;
    as3s3) echo "--program chain --nodes 3 --S 3 --ops 2 --view stream --curriculum 0 --updates 3000 --eval_every 100 --dep 1" ;;
    as5s1) echo "--program chain --nodes 5 --S 1 --ops 2 --view stream --curriculum 0 --updates 6000 --eval_every 200 --dep 1" ;;
    as5s3) echo "--program chain --nodes 5 --S 3 --ops 2 --view stream --curriculum 0 --updates 6000 --eval_every 200 --dep 1" ;;
  esac
}
FIX="--center 1 --eps_em 0.1"
RLFIX="--rl_ent 0.01"

if [ "$TIER" = main ]; then
  for s in 0 1; do
    for tn in as3s1 as5s1 as3s3 as5s3; do
      T=$(task "$tn")
      job "rd_${tn}_backprop_s$s" $T --arm backprop --seed "$s"
      job "rd_${tn}_em_s$s" $T --arm em $FIX --seed "$s"
      job "rd_${tn}_dreamer_em_s$s" $T --arm dreamer --em 1 $FIX --seed "$s"
      job "rd_${tn}_reinforce_s$s" $T --arm reinforce $RLFIX --seed "$s"
      job "rd_${tn}_root_s$s" $T --arm root --seed "$s"
      job "rd_${tn}_oracle_s$s" $T --arm oracle --seed "$s"
    done
    for tn in as3s1 as5s1; do
      job "rd_${tn%s1}_plain_s$s" $(task "$tn") --arm plain --seed "$s"
    done
  done
fi

wait
if [ $DRY -eq 1 ]; then echo "$COUNT jobs"; exit 0; fi
"$PY" rdreamer.py --summary "$OUT" > "$OUT/summary_rd.out" 2>&1
echo "$(date '+%F %T') all done; tables: $OUT/summary_rd.txt" | tee -a "$QUEUE"
