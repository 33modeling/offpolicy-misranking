import json
import random
from pathlib import Path

import numpy as np
import pytest

from v10lib import rule as v10
from v11lib import rules


def at(ds, name):
    return rules.first([(25 * (i + 1), d) for i, d in enumerate(ds)], rules.REPLAY[name])


def test_the_worked_paths_of_the_plan():
    assert at([-1], "SEQ") is None and at([0, 0], "SEQ") is None
    assert at([-1, -1], "SEQ") == 50
    assert at([5, -1, -1], "SEQ") is None
    assert at([-2, 0, -1], "T") == 75 and at([-2, 0, -1], "N") is None


def test_rule_t_is_the_temporal_rule_of_the_trainer():
    from srgc_rebuttal.srgc import TemporalRule
    rng = random.Random(0)
    for _ in range(400):
        ds = [rng.choice([-2.0, -1.0, 0.0, 1.0, 1.5]) for _ in range(10)]
        rule, seen = TemporalRule(25), None
        for i, d in enumerate(ds):
            if rule.observe(25 * (i + 1), d):
                seen = 25 * (i + 1)
                break
        assert at(ds, "T") == seen


def _data(seed, n=40):
    rng = np.random.default_rng(seed)
    m = {c: rng.normal(size=n).tolist() for c in v10.CELLS}
    s = {c: rng.normal(size=n).tolist() for c in v10.CELLS}
    return m, s, (-np.abs(rng.integers(0, 9, n) / 8 - 0.5)).tolist()


def d_of(m, s, q):
    a, b, _, _ = v10.crossfit(m, s, q)
    return a - b


def test_d_equals_an_independent_loop_and_has_its_invariances():
    for seed in range(5):
        m, s, q = _data(seed)
        d = d_of(m, s, q)
        assert d == pytest.approx(rules.check_loop(m, s, q), abs=1e-12)
        swap = {"A1": "B1", "A2": "B2", "B1": "A1", "B2": "A2"}
        assert d_of({c: m[swap[c]] for c in m}, {c: s[swap[c]] for c in s}, q) == pytest.approx(d, abs=1e-12)
        order = np.random.default_rng(seed).permutation(40)
        assert d_of({c: [m[c][j] for j in order] for c in m}, {c: [s[c][j] for j in order] for c in s},
                    [q[j] for j in order]) == pytest.approx(d, abs=1e-12)
        ds = [d, -d, 0.3 * d, -2 * d]
        assert at(ds, "SEQ") == at([7 * x for x in ds], "SEQ") and at(ds, "T") == at([7 * x for x in ds], "T")


def test_selection_strength_constant_matches_simulation():
    c = json.loads((Path(v10.RULE_PATH)).read_text())["c_kn"]["value"]
    mean, se = rules.c_kn_numeric(4, 40, draws=60000)
    assert abs(mean - c) < 5 * se
