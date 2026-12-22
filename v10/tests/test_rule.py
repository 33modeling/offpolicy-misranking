"""The frozen rule: algebraic identities, the null behaviour of the statistic, and the regression on recorded values."""

import json
import math
import random
import statistics
from pathlib import Path

import pytest

from v10lib import rule

FIXTURE = Path(__file__).parent / "fixtures" / "v8_contrast_replay.json"


def test_rule_file_is_the_implemented_one():
    r, sha = rule.load_rule()
    assert len(sha) == 64 and r["rule"] == "self_normalized_sum_v1" and set(r["arms"]) >= {"seq", "seq_refresh", "seq2"}
    assert r["refresh"]["threshold"] == 0.15 and r["two_way"]["probe_every"] == 50
    with pytest.raises(ValueError):
        rule.validate_rule({**r, "statistic": "something_else"})


def test_rule_module_has_no_numeric_dependency():
    src = Path(rule.__file__).read_text()
    assert "import numpy" not in src and "import torch" not in src


def test_one_check_never_fires():
    for d in (-5.0, -1e-9, 0.0, 3.0):
        assert not rule.decide([d])["switch"]


def test_two_checks_fire_exactly_when_both_negative():
    rng = random.Random(0)
    for _ in range(20000):
        d1, d2 = rng.gauss(0, 1), rng.gauss(0, 1)
        assert rule.decide([d1, d2])["switch"] == (d1 < 0 and d2 < 0)
    assert not rule.decide([-1.0, 0.0])["switch"] and not rule.decide([0.0, 0.0])["switch"]


def test_equals_one_sample_t_below_minus_one():
    rng = random.Random(1)
    seen = 0
    for _ in range(20000):
        n = rng.randint(2, 10)
        ds = [rng.gauss(rng.choice((-0.5, 0, 0.5)), 1) for _ in range(n)]
        t = statistics.mean(ds) / (statistics.stdev(ds) / math.sqrt(n))
        if abs(t + 1) < 1e-9:
            continue
        assert rule.decide(ds)["switch"] == (t < -1)
        assert rule.t_statistic(ds) == pytest.approx(t)
        seen += rule.decide(ds)["switch"]
    assert 0 < seen < 20000


def test_mirrored_rule_is_the_rule_on_negated_values():
    rng = random.Random(2)
    for _ in range(2000):
        ds = [rng.gauss(0, 1) for _ in range(rng.randint(1, 8))]
        assert rule.decide(ds, direction=+1)["switch"] == rule.decide([-d for d in ds])["switch"]


def cells(a_a, a_b):
    """Cells for tests of the secondary forms: both validation halves equal, cosine replaced by the half score."""
    m = {"A1": [2 * x for x in a_a], "A2": [2 * x for x in a_a], "B1": [2 * x for x in a_b], "B2": [2 * x for x in a_b]}
    return m, m


def test_statistic_by_hand():
    q = [4, 3, 2, 1, 0]
    m = {"A1": [1.0, 2.0, 3.0, 0.0, 5.0], "A2": [1.5, 1.0, 2.5, 0.5, 4.0], "B1": [0.5, 2.5, 2.0, 1.0, 3.0],
         "B2": [1.0, 1.5, 3.5, 0.0, 4.5]}
    s = {"A1": [0.1, 0.4, 0.3, 0.0, 0.9], "A2": [0.2, 0.1, 0.5, 0.0, 0.7], "B1": [0.0, 0.6, 0.2, 0.1, 0.5],
         "B2": [0.3, 0.2, 0.8, 0.1, 0.9]}
    a_a, a_b = [1.0, 2.0, 3.0, 0.0, 5.0], [1.5, 1.0, 2.5, 0.5, 4.0]
    out = rule.check_statistics(m, s, a_a, a_b, q, 2)
    n = 5
    cov = lambda u, w: sum((x - sum(u) / n) * (y - sum(w) / n) for x, y in zip(u, w)) / (n - 1)  # noqa: E731
    z = lambda u: [(x - sum(u) / n) / math.sqrt(cov(u, u)) for x in u]  # noqa: E731
    mbar = [(m["A1"][j] + m["A2"][j] + m["B1"][j] + m["B2"][j]) / 4 for j in range(n)]
    first = (cov(z(s["A1"]), m["B2"]) + cov(z(s["A2"]), m["B1"]) + cov(z(s["B1"]), m["A2"])
             + cov(z(s["B2"]), m["A1"])) / 4
    assert out["gain_alignment"] == pytest.approx(first)
    assert out["gain_cached"] == pytest.approx(cov(z(q), mbar))
    assert out["D"] == pytest.approx(first - cov(z(q), mbar)) and out["mean_mbar"] == pytest.approx(sum(mbar) / n)
    half = [(x + y) / 2 for x, y in zip(a_a, a_b)]
    assert out["inner_product"] == pytest.approx(cov(a_a, a_b) / math.sqrt(cov(half, half)) - cov(z(q), half))
    assert out["rho_hat"] == pytest.approx(statistics.correlation(a_a, a_b))
    assert out["r_c_hat"] == pytest.approx(statistics.correlation(q, [x + y for x, y in zip(a_a, a_b)]))
    top = lambda v: sorted(range(n), key=lambda j: (-v[j], j))[:2]  # noqa: E731
    k = 0.5 * sum(sum(h[j] for j in top(f)) / 2 - sum(h[j] for j in top(q)) / 2 for f, h in ((a_a, a_b), (a_b, a_a)))
    assert out["top_k"] == pytest.approx(k)
    # D is linear in the scale of m, invariant to an increasing affine map of q and of each ranking score
    big = rule.check_statistics({c: [3 * x for x in v] for c, v in m.items()},
                                {c: [5 * x + 1 for x in v] for c, v in s.items()}, a_a, a_b, [10 * x + 7 for x in q], 2)
    assert big["D"] == pytest.approx(3 * out["D"])
    assert rule.budget_lambda(4.0, 25, 0.5, 0.2, 1.694) == pytest.approx(4.0 / 25 * (0.5 / 1.694 + 0.2))


def test_constant_scores_give_zero_not_an_error():
    m, s = cells([1.0] * 6, [2.0] * 6)
    out = rule.check_statistics(m, s, [1.0] * 6, [2.0] * 6, [5, 4, 3, 2, 1, 0], 2)
    assert out["D"] == 0.0 and out["rho_hat"] is None and out["r_c_hat"] is None


def test_validation_halves():
    assert rule.validation_halves(5) == ([0, 2, 4], [1, 3])
    with pytest.raises(ValueError):
        rule.validation_halves(1)


def simulate(reps, *, signal, seed, n=40, dim=24, n_val=8):
    """Checks built from vectors as the engine builds them: candidate j has true gradient g (+ signal * u_j), its two
    response halves add independent noise; the validation prompts are noisy copies of one direction, split by position
    parity. Returns per check: the first term of D, the same covariance without any split (rank and measure with the
    full vectors), and D."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(seed)

    def cosine(g, v):
        den = np.linalg.norm(g, axis=1) * np.linalg.norm(v)
        return np.divide(g @ v, den, out=np.zeros(len(g)), where=den > 0)
    out = {"first": [], "unsplit": [], "D": []}
    for _ in range(reps):
        g = rng.normal(size=dim)
        true = g + signal * rng.normal(size=(n, dim))
        pbar = {h: true + 2.0 * rng.normal(size=(n, dim)) for h in "AB"}
        vals = g + 3.0 * rng.normal(size=(n_val, dim))
        vbar = {"1": vals[0::2].mean(axis=0), "2": vals[1::2].mean(axis=0)}
        v, p = vals.mean(axis=0), (pbar["A"] + pbar["B"]) / 2
        m = {h + w: (pbar[h] @ vbar[w]).tolist() for h in "AB" for w in "12"}
        s = {h + w: cosine(pbar[h], vbar[w]).tolist() for h in "AB" for w in "12"}
        q = rng.permutation(n).tolist()
        a_a, a_b = (pbar["A"] @ v / 2).tolist(), (pbar["B"] @ v / 2).tolist()
        res = rule.check_statistics(m, s, a_a, a_b, q, 4)
        out["first"].append(res["gain_alignment"])
        out["D"].append(res["D"])
        out["unsplit"].append(rule.covariance(rule.standardize(cosine(p, v).tolist()), (p @ v).tolist()))
    return out


def test_no_real_differences_first_term_is_zero_and_the_unsplit_form_is_not():
    """Candidates with identical true gradients and noisy validation halves: the cross-fitted first term has mean 0
    within Monte Carlo error (and so has D, q being an unrelated ranking); ranking and measuring with the same
    responses and the same validation gradient gives a clearly positive value."""
    out = simulate(3000, signal=0.0, seed=11)
    for name in ("first", "D"):
        xs = out[name]
        se = statistics.stdev(xs) / math.sqrt(len(xs))
        assert abs(statistics.mean(xs)) < 3.5 * se, (name, statistics.mean(xs), se)
    xs = out["unsplit"]
    assert statistics.mean(xs) > 10 * statistics.stdev(xs) / math.sqrt(len(xs))


def test_real_differences_give_a_positive_first_term():
    out = simulate(400, signal=1.0, seed=12)
    xs = out["first"]
    assert statistics.mean(xs) > 5 * statistics.stdev(xs) / math.sqrt(len(xs))


def test_secondary_forms_under_the_null():
    """The earlier forms, independent half scores and an unrelated q: the numerator of the inner-product form, the
    half-selector form and the top-k contrast have mean 0; the inner-product form itself divides by sd_j(a/2), which
    grows with the same covariance, and is slightly negative (about -0.02 in units of the half-score sd)."""
    rng = random.Random(3)
    n, k, reps = 40, 4, 4000
    acc = {"inner_product": [], "cov_halves": [], "half_selector": [], "top_k": []}
    for _ in range(reps):
        a_a = [rng.gauss(0, 1) for _ in range(n)]
        a_b = [rng.gauss(0, 1) for _ in range(n)]
        q = list(range(n))
        rng.shuffle(q)
        m, s = cells(a_a, a_b)
        out = rule.check_statistics(m, s, a_a, a_b, q, k)
        for name in acc:
            acc[name].append(out[name])
    for name in ("cov_halves", "half_selector", "top_k"):
        xs = acc[name]
        se = statistics.stdev(xs) / math.sqrt(reps)
        assert abs(statistics.mean(xs)) < 4 * se, (name, statistics.mean(xs), se)
    mean = statistics.mean(acc["inner_product"])
    assert -0.035 < mean < -0.005


def test_recorded_contrasts_through_the_cumulative_rule():
    """Regression: the SR-GC contrasts recorded by the 20 monitored V8 runs, fed through the rule, give the switch
    updates and the mean update-275 reward of the earlier offline replay (t < -1 with n >= 2)."""
    fx = json.loads(FIXTURE.read_text())
    for cohort, data in fx["cohorts"].items():
        switches, rewards = [], []
        for seed in data["seeds"]:
            checks = [(u, d) for u, d in data["d"][seed]]
            t = rule.rule_seq(checks)
            assert t == rule.rule_threshold(1.0)(checks) == rule.replay(checks)[0]
            switches.append(t)
            branch = "on_continued" if t is None else f"fixed_sr_t{t:03d}"
            rewards.append(100 * data["reward_fraction"][seed][branch])
        assert switches == fx["expected_switch"][cohort], cohort
        assert round(statistics.mean(rewards), 2) == fx["expected_mean_percent"][cohort], cohort


def test_control_rules():
    checks = [(25, 0.5), (50, -0.4), (75, -0.5), (100, -0.6), (125, -0.6)]
    assert rule.rule_first_negative(checks) == 50
    assert rule.rule_one_shot_sign(checks) is None           # first check positive: Alignment to the end
    assert rule.rule_one_shot_sign([(25, -0.1)] + checks[1:]) == 25
    assert rule.rule_two_negative(checks) == 75
    assert rule.rule_consecutive(3)(checks) == 100
    assert rule.rule_running_sum(checks) == 75
    assert rule.rule_seq(checks) == 125
    assert rule.rule_threshold(2.0)(checks) is None
    assert rule.rule_threshold(0.5)(checks) == 100
    # S_n < -x V_n (manuscript controls): S/V after each check 1.0, 0.156, -0.492, -0.990, -1.362
    assert rule.rule_scaled(1.0)(checks) == rule.rule_seq(checks) == 125
    assert rule.rule_scaled(0.5)(checks) == 100
    assert rule.rule_scaled(1.5)(checks) is None
    assert rule.rule_scaled(2.0)(checks) is None


def test_scaled_controls_reproduce_the_development_replay():
    """The x = 0.5 / 1.5 / 2 rows of the manuscript replay (S_n < -x V_n) on the recorded V8 contrasts."""
    fx = json.loads(FIXTURE.read_text())
    want = {"olmo_math": {0.5: [25, 25, 125, 25, 25], 1.5: [75, 125, 200, 75, 75], 2.0: [250, None, None, 125, None]},
            "olmo_mbpp": {0.5: [25, 100, 25, 100, 25], 1.5: [75, 200, None, 150, None], 2.0: [150, None, None, 225, None]}}
    for cohort, rows in want.items():
        data = fx["cohorts"][cohort]
        for x, expected in rows.items():
            got = [rule.rule_scaled(x)([(u, d) for u, d in data["d"][seed]]) for seed in data["seeds"]]
            assert got == expected, (cohort, x, got)


def test_drift_value():
    assert rule.drift([], []) == (None, None)
    value, signed = rule.drift([0.5, 0.25, 1.0], [0.5, 0.5, 0.5])
    assert value == pytest.approx(0.25) and signed == pytest.approx(0.25 / 3)


def test_half_indices():
    assert rule.half_indices(8, 4) == ([0, 1, 2, 3], [4, 5, 6, 7])
    with pytest.raises(ValueError):
        rule.half_indices(8, 8)
