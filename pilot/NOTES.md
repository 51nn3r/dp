# Pilot: refining a whole window over passes, a gate decides when and how to think (2026-11-29)

Russian copy: NOTES_ru.md. Code: refine.py (docstring = design). Queue: refine.sh.

## Setting
Task a + b, 12 digits, answer window 13 digits, least significant first. Difficulty = longest run of digit pairs summing to 9 (planted after a pair that does or does not carry, 1/2 each).
Experts rewrite the whole window per pass: small (1 layer, attention radius 1, cost 1) and big (2 layers, radius 3,
cost 3); trained once, supervised, on their own windows; then frozen. Luck: after a pass each position becomes a
random digit with probability eps. Gate: before each pass chooses small / big / STOP (at most 16 decisions).
Reward only at the end: 1[all digits right] - lam * cost. The arms differ only in the credit of each decision
(terminal, critic1, critic0, phi, noop, phi_wm; see refine.py). Same tasks per update for all arms (128 tasks x 4
plays), 3000 updates, 5 seeds (3 for secondary sets). Test: 4096 fixed tasks, fixed noise, greedy gate.

## Hypotheses and what counts as confirmed (fixed before the run)
- H1 (thinking helps, the testbed is valid): accuracy grows with passes; tasks with longer carry chains need more
  passes; big needs fewer passes than small. Confirmed if small reaches >= 0.95 by 16 passes and its accuracy after
  2 passes falls with the chain bin; big after 4 passes >= small after 8. Table: experts_s*.log "H1".
- H2 (learning when and which expert pays off): the best credit arm beats every heuristic (best fixed plan, "repeat
  until the window stops changing") in test reward, and spearman(passes, chain) > 0.3. Oracle (knows the noise) is
  an upper bound, not a target.
- H3 (credit matters): at eps 0.03 phi beats terminal in final test reward and in mean test reward over the curve,
  paired by seed, all 5 seeds the same sign or the mean gap > 2 sd; at eps 0 the gap is smaller.
- H4 (the old game fails): noop is below phi and not above terminal.
- H5 (a world model can stand in for the experts): phi_wm vs phi with the same coalitions: corr > 0.8; phi_wm final
  reward within 0.02 of phi while its real passes are (1 + 2M + 1) times fewer.
- H6 (where it should not help): lam 0 (nothing to save) and one difficulty for all tasks: phi - terminal near 0.
Not in this run: chunking decisions into segments, the gate trained jointly with the experts, a real LLM.

## Commands (server)
    ./push.sh                                   # here: upload to ~/dp_pilot
    cd ~/dp_pilot && mkdir -p runs/refine && nohup ./refine.sh --gpu 0,1 > runs/refine/all.out 2>&1 &
    tail -f runs/refine/queue.txt               # progress; per job: runs/refine/NAME.log
    python3 refine.py --summary runs/refine     # tables (also written at the end: runs/refine/summary.txt)
    ./pull.sh                                   # here: results into runs_server/
