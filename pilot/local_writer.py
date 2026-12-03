"""Local (CPU) run of experiment 17, smaller than on the server: can a method learn WHERE to store intermediate results?
Trees with as few cells as the program needs; a step sees only its own inputs and the cells (--view own); the length
curriculum gives the values, so what is left is the writer (a discrete choice with no gradient: ordinary training never
trains it). Results: runs/exp17_writer_local/ (README.txt). 3 jobs at once, a job with a result is skipped.
  python3 local_writer.py            run the queue
  python3 local_writer.py --dry      print it
  python3 local_writer.py --extra    the same tasks for ordinary training with the writer learned by REINFORCE (1 job)
  python3 local_writer.py --rl       pure REINFORCE, no gradient anywhere (the black-box competitor; 1 job)
  python3 local_writer.py --priority tree7 first (the decisive comparison), then REINFORCE, then the rest (3 jobs)
  python3 local_writer.py --next     the uniform cell prior (--cell_prior uniform) and the missing seeds; at most 4 jobs
                                     at once on the machine, jobs already running are skipped
"""

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("runs/exp17_writer_local")
COMMON = ["--view", "own", "--curriculum", "1", "--dep", "1", "--d", "64", "--width", "64", "--dd", "64", "--batch", "64",
          "--test", "512", "--test_tasks", "128", "--eval_every", "100", "--log_every", "50", "--device", "cpu"]
FIX = ["--center", "1", "--eps_em", "0.1"]
ARMS = {"backprop": ["--arm", "backprop"], "root": ["--arm", "root"], "oracle": ["--arm", "oracle"],
        "em": ["--arm", "em"] + FIX, "dreamer_em": ["--arm", "dreamer", "--em", "1"] + FIX}
TASKS = {"t3s2": ["--program", "tree", "--nodes", "3", "--S", "2", "--updates", "2500"],
         "t7s4": ["--program", "tree", "--nodes", "7", "--S", "4", "--updates", "5000"]}
# tree3 with 2 cells: seeds 0, 3, 4 start with a writer that destroys a needed value, seed 1 does not (measured at d 64)
ARMS["backprop_wrl"] = ["--arm", "backprop", "--writer_rl", "1", "--rl_ent", "0.01"]   # the writer by REINFORCE
MAIN = ("backprop", "root", "oracle", "em", "dreamer_em")
JOBS = [("t3s2", arm, s) for s in (0, 3, 4, 1) for arm in MAIN] + [("t7s4", arm, s) for s in (0, 1, 2) for arm in MAIN]
EXTRA = [("t3s2", "backprop_wrl", s) for s in (0, 3, 4, 1)] + [("t7s4", "backprop_wrl", s) for s in (0, 1, 2)]
ARMS["reinforce"] = ["--arm", "reinforce", "--rl_ent", "0.01"]       # no gradient anywhere: every choice by reward
RL = [("t3s2", "reinforce", s) for s in (0, 3)] + [("t7s4", "reinforce", s) for s in (0, 1)]
ARMS["em_ucell"] = ARMS["em"] + ["--cell_prior", "uniform"]                 # cells weighed against a uniform prior
ARMS["dreamer_em_ucell"] = ARMS["dreamer_em"] + ["--cell_prior", "uniform"]
NEXT = [("t7s4", "em_ucell", 0), ("t3s2", "em_ucell", 0), ("t7s4", "em_ucell", 1), ("t7s4", "em", 2),
        ("t7s4", "em_ucell", 2), ("t7s4", "dreamer_em_ucell", 0), ("t3s2", "em_ucell", 3), ("t7s4", "dreamer_em", 2),
        ("t7s4", "dreamer_em_ucell", 1), ("t7s4", "backprop", 0), ("t7s4", "root", 0), ("t7s4", "oracle", 0)]
SLOTS = 4                                 # rdreamer jobs at once on this machine (4 cores, 8 GB), counting any started elsewhere
LOCK = threading.Lock()


def running():
    """Names of the rdreamer.py jobs running now (from /proc), whoever started them."""
    names = set()
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                a = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
            except OSError:
                continue
            if len(a) > 3 and a[1].endswith(b"rdreamer.py") and a[2] == b"--name":
                names.add(a[3].decode())
    return names
PRIORITY = ([("t7s4", a, 0) for a in ("em", "dreamer_em")] + [("t7s4", a, 1) for a in ("em", "dreamer_em")]
            + [("t7s4", a, 0) for a in ("backprop", "root", "oracle")] + [("t7s4", a, 1) for a in ("backprop", "root", "oracle")]
            + [("t7s4", a, 2) for a in MAIN] + RL + [("t3s2", a, 1) for a in ("oracle", "em", "dreamer_em", "backprop")])


def run(job):
    task, arm, seed = job
    name = f"rd_{task}_{arm}_s{seed}"
    if (OUT / f"{name}.json").exists():
        return name, "skip"
    cmd = [sys.executable, "rdreamer.py", "--name", name, "--out", str(OUT), "--seed", str(seed)] + TASKS[task] + ARMS[arm] + COMMON
    with LOCK:                            # wait for a free slot; never start a job that is already running
        while True:
            now = running()
            if name in now:
                return name, "skip: already running"
            if len(now) < SLOTS:
                break
            time.sleep(30)
        t0 = time.time()
        fh = open(OUT / f"{name}.out", "w")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(3)
    rc = proc.wait()
    fh.close()
    return name, f"exit {rc} in {time.time() - t0:.0f}s"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "README.txt").write_text(
        "Experiment 17 (local CPU, small): learning where to store intermediate results. Trees with as few cells as the\n"
        "program needs (tree3: 2, tree7: 4), a step sees only its own inputs and the cells, length curriculum. Arms:\n"
        "backprop (never trains the writer), root (last step only), oracle (true values, writer untrained), em and\n"
        "dreamer_em (weighted runs, which also teach the writer). Metric needed_value_overwritten: the share of tasks\n"
        "where the writer destroyed a value a later node still reads. Code: rdreamer.py, local_writer.py.\n")
    jobs, workers = ((EXTRA, 1) if "--extra" in sys.argv else (RL, 1) if "--rl" in sys.argv
                     else (PRIORITY, 3) if "--priority" in sys.argv else (NEXT, SLOTS) if "--next" in sys.argv
                     else (JOBS, 3))
    if "--dry" in sys.argv:
        for j in jobs:
            print(j)
        print(len(jobs), "jobs")
        return
    with ThreadPoolExecutor(workers) as pool:
        for name, res in pool.map(run, jobs):
            print(time.strftime("%H:%M:%S"), name, res, flush=True)
    subprocess.call([sys.executable, "rdreamer.py", "--summary", str(OUT)])


if __name__ == "__main__":
    main()
