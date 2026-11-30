"""Knights and knaves puzzles with a unique solution: generator, solver, text. Own code.
A statement is a small formula over the roles (True = knight). A knight's statement is true, a knave's false."""

from __future__ import annotations

import itertools
import random

NAMES = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Jack", "Kate", "Leo", "Mary",
         "Nick", "Olivia", "Paul", "Rose", "Sam", "Tom", "Anna", "Ben"]


def statement(rng: random.Random, speaker: int, n: int):
    """(kind, args) of a random statement by speaker about the others (and maybe itself)."""
    others = [i for i in range(n) if i != speaker]
    kind = rng.choice(["is", "is", "both", "either", "same", "different", "if"])
    if kind == "is":
        return ("is", (rng.choice(others), rng.random() < 0.5))
    a, b = rng.sample(range(n), 2)                 # a pair may include the speaker
    if kind in ("both", "either", "if"):
        return (kind, (a, rng.random() < 0.5, b, rng.random() < 0.5))
    return (kind, (a, b))


def holds(st, roles) -> bool:
    kind, x = st
    if kind == "is":
        return roles[x[0]] == x[1]
    if kind == "both":
        return roles[x[0]] == x[1] and roles[x[2]] == x[3]
    if kind == "either":
        return roles[x[0]] == x[1] or roles[x[2]] == x[3]
    if kind == "if":
        return (not roles[x[0]] == x[1]) or roles[x[2]] == x[3]
    if kind == "same":
        return roles[x[0]] == roles[x[1]]
    return roles[x[0]] != roles[x[1]]


def solutions(statements, n):
    out = []
    for roles in itertools.product([True, False], repeat=n):
        if all(holds(st, roles) == roles[s] for s, st in statements):
            out.append(roles)
    return out


def make(rng: random.Random, n: int, tries: int = 500):
    """(names, statements [(speaker, st)], solution) with exactly one solution: one statement per inhabitant,
    then more random statements (at most 2n in all) while several solutions remain."""
    for _ in range(tries):
        names = rng.sample(NAMES, n)
        sts = [(s, statement(rng, s, n)) for s in range(n)]
        sol = solutions(sts, n)
        while len(sol) > 1 and len(sts) < 2 * n:
            s = rng.randrange(n)
            sts.append((s, statement(rng, s, n)))
            sol = solutions(sts, n)
        if len(sol) == 1:
            sts.sort(key=lambda x: x[0])
            return names, sts, sol[0]
    raise RuntimeError("no unique puzzle found")


def text(names, sts, words=("knight", "knave")) -> str:
    kn, kv = words

    def role(flag):
        return f"a {kn}" if flag else f"a {kv}"

    def plural(flag):
        return f"{kn}s" if flag else f"{kv}s"

    lines = [f"Each inhabitant of an island is either a {kn}, who always tells the truth, or a {kv}, who always "
             f"lies. You meet {len(names)} inhabitants: " + ", ".join(names) + "."]
    for s, (kind, x) in sts:
        if kind == "is":
            say = f"{names[x[0]]} is {role(x[1])}"
        elif kind == "both":
            say = f"{names[x[0]]} is {role(x[1])} and {names[x[2]]} is {role(x[3])}"
        elif kind == "either":
            say = f"{names[x[0]]} is {role(x[1])} or {names[x[2]]} is {role(x[3])}"
        elif kind == "if":
            say = f"if {names[x[0]]} is {role(x[1])}, then {names[x[2]]} is {role(x[3])}"
        elif kind == "same":
            say = f"{names[x[0]]} and {names[x[1]]} are both {plural(True)} or both {plural(False)}"
        else:
            say = f"{names[x[0]]} and {names[x[1]]} are of different kinds"
        lines.append(f'{names[s]} says: "{say}."')
    lines.append(f"Who is a {kn} and who is a {kv}?")
    return " ".join(lines)
