"""Holm-adjusted p values count the contrasts that are not measured yet: a report made while runs are waiting must not show
a value adjusted for a smaller family."""
import pytest

from v9lib import collect, revision

SEEDS = [5, 6, 7, 8, 9]


def con(measured):
    a = {s: 0.40 + 0.01 * (s % 3) for s in SEEDS}
    full = {s: v - 0.03 - 0.001 * s for s, v in a.items()}
    return {k: collect.contrast(a, full if k in measured else {5: 0.1}, SEEDS, k) for k in "xyz"}


def test_one_measured_contrast_of_three():
    c = con("x")
    assert revision._family(c) == {"members": ["x", "y", "z"], "measured": ["x"], "complete": False}
    p = c["x"]["p_t"]
    assert c["x"]["p_t_holm"] == pytest.approx(min(1.0, 3 * p)) and "p_t_holm" not in c["y"]
    assert revision._p(c["x"]) == f"{p:.3f} ({3 * p:.3f})" and revision._p(c["y"]) == "--"


def test_a_complete_family_is_adjusted_as_before():
    from v9lib.reviewer import holm
    c = con("xyz")
    assert revision._family(c)["complete"]
    assert [c[k]["p_t_holm"] for k in "xyz"] == holm([c[k]["p_t"] for k in "xyz"])


def test_tau_grid_counts_the_switch_times_that_are_not_measured(monkeypatch):
    from v9lib import reviewer
    seeds, taus = reviewer.SEEDS, (25, 50, 75)
    base = {s: 0.40 for s in seeds}
    runs = {"on_continued": base, "fixed_sr_t025": {s: 0.41 + 0.001 * (s % 3) for s in seeds},
            "fixed_sr_t050": {s: None for s in seeds}, "fixed_sr_t075": {s: None for s in seeds}}
    monkeypatch.setattr(reviewer, "bank_tau_table", lambda cohort: ({"equal_budget": runs, "matched_update": runs}, taus, None))
    out = reviewer.x22_tables(25)[0]
    rows = out["cohorts"]["equal_budget"]["tau_grid_tests"]["olmo_math"]["alignment"]
    assert rows[0]["p_t_holm"] == pytest.approx(3 * rows[0]["p_t"]) and rows[1]["p_t_holm"] is None
