from v10lib import report, rule


def test_check_series_needs_every_state():
    ok = [(25, {"check": {"D": 0.1, "D_budget_aware": -0.2}}), (50, {"check": {"D": -0.3, "D_budget_aware": -0.4}})]
    assert report.check_series(ok, "D_budget_aware") == [(25, -0.2), (50, -0.4)]
    assert report.check_series(ok + [(75, None)], "D") is None
    assert report.check_series(ok + [(75, {"check": {"D": 0.0}})], "D_budget_aware") is None


def test_budget_aware_series_can_switch_where_d_does_not():
    ok = [(25, {"check": {"D": 0.1, "D_budget_aware": -0.2}}), (50, {"check": {"D": 0.05, "D_budget_aware": -0.4}})]
    assert rule.rule_seq(report.check_series(ok, "D")) is None
    assert rule.rule_seq(report.check_series(ok, "D_budget_aware")) == 50
