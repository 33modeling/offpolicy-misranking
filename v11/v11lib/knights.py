"""Knights-and-knaves puzzles of stage f19, made by this file (no download, no licence).

Every person is a knight (tells the truth) or a knave (lies) and says one sentence. A puzzle is kept when exactly one
assignment fits all sentences, checked by trying every assignment. The answer is one integer: one digit per person in the
order of the question, 1 for a knight and 2 for a knave, so the verifier of the MATH cohorts grades it unchanged."""

from __future__ import annotations

import itertools
import random

NAMES = ("Ava", "Ben", "Cora", "Dan", "Ella", "Finn", "Gina", "Hugo", "Iris", "Jack", "Kara", "Liam", "Mona", "Noah", "Opal", "Paul")
KINDS = ("knight", "knave", "same", "different", "either", "count")


def holds(s, world):
    """Truth of a sentence; world[i] is True for a knight."""
    kind, *a = s
    if kind == "knight":
        return world[a[0]]
    if kind == "knave":
        return not world[a[0]]
    if kind == "same":
        return world[a[0]] == world[a[1]]
    if kind == "different":
        return world[a[0]] != world[a[1]]
    if kind == "either":                       # first is a knave, or second is a knight, or both
        return (not world[a[0]]) or world[a[1]]
    if kind == "count":
        return sum(world) == a[0]
    raise ValueError(f"unknown sentence {s}")


def solutions(sentences):
    n = len(sentences)
    return [w for w in itertools.product((True, False), repeat=n) if all(holds(s, w) == w[i] for i, s in enumerate(sentences))]


def text(s, names):
    kind, *a = s
    if kind in ("knight", "knave"):
        return f"{names[a[0]]} is a {kind}."
    if kind == "same":
        return f"{names[a[0]]} and {names[a[1]]} are of the same kind."
    if kind == "different":
        return f"{names[a[0]]} and {names[a[1]]} are of different kinds."
    if kind == "either":
        return f"{names[a[0]]} is a knave or {names[a[1]]} is a knight, or both."
    return f"Exactly {a[0]} of us {'is a knight' if a[0] == 1 else 'are knights'}."


def sentence(rng, n, speaker):
    others = [i for i in range(n) if i != speaker]
    kind = KINDS[rng.randrange(len(KINDS))]
    if kind in ("knight", "knave"):
        return (kind, others[rng.randrange(len(others))])
    if kind == "count":
        return (kind, rng.randrange(n + 1))
    a = others.pop(rng.randrange(len(others)))
    return (kind, a, others[rng.randrange(len(others))])


def puzzle(rng, n):
    while True:
        said = tuple(sentence(rng, n, i) for i in range(n))
        found = solutions(said)
        if len(found) == 1:
            break
    left = list(NAMES)
    names = [left.pop(rng.randrange(len(left))) for _ in range(n)]
    listed = ", ".join(names[:-1]) + f" and {names[-1]}"
    question = (f"On an island every person is either a knight, who always tells the truth, or a knave, who always lies. You meet {n} people: {listed}.\n"
                + "\n".join(f"{names[i]} says: \"{text(s, names)}\"" for i, s in enumerate(said))
                + f"\nWho is a knight and who is a knave? Give the answer as one {n}-digit number without spaces, one digit per person in the order "
                + f"{', '.join(names)}: 1 for a knight, 2 for a knave.")
    return said, {"question": question, "digits": "".join("1" if k else "2" for k in found[0]), "people": n}


def make(seed, people, per_size):
    """`per_size` puzzles for each number of people; no two share their sentences."""
    rng, seen, out = random.Random(seed), set(), []
    for n in people:
        have = 0
        while have < per_size:
            said, row = puzzle(rng, n)
            if said in seen:
                continue
            seen.add(said)
            out.append(row)
            have += 1
    order = [rng.random() for _ in out]
    return [out[k] for k in sorted(range(len(out)), key=lambda k: (order[k], k))]
