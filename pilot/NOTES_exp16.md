# Experiment 16: the middle task (2026-12-02). Code: rdreamer.py; queue: rd4.sh; results: runs/exp16_addsub/

Russian copy: NOTES_exp16_ru.md. Before: NOTES_exp15.md.
Why: exp 14's tasks had a loophole (the answer partly guessed from the last input; every method learned only that);
exp 15's Latin squares had no partial signal at all (until the whole chain is right the answer tells nothing): no
method learned, not even backprop or a plain transformer; only the oracle. The method can only win in between: a task
where every right step helps.
Task: chains of 3 / 5 additions or subtractions mod 7, the op of each step visible, each step sees only the cells and
its next input, full length. Guessing from the last op and input gives 1/7 (checked: 0.15). One cell (s1) vs three
cells (s3): with one cell the system does not have to learn where it put the result.
Arms as in exp 15 (the weighted runs with the anti-collapse parts, REINFORCE with entropy, backprop, root, oracle,
plain); 2 seeds.
My additions: the task (add / sub with visible ops), the one-cell variant, 2 seeds.
Criteria: who beats 1/7 clearly (> 0.3) with the answer depending on every step (> 0.3); whether one cell helps
everyone (then finding the cell was the obstacle); dreamer_em / em against backprop and reinforce.
