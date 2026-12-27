"""Which saved runs make up a policy, for every setting, seed and policy of the plan, and what they cost.

A policy is a list of segments (run, updates (lo, hi]). An online arm is one segment. A policy that leaves the main
arm after its switch (return, refresh, other destination) is the main arm's run up to that update and a branch started
from its saved state: the branch gets the same model, optimizer, draws and seeds an uninterrupted run has at that update
(test_v11_engine.py), so only the part that differs is trained. Measurements such a policy needs are added as charges."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from v9lib import env
from v9lib.common import Blocked, bank, is_complete, read_json, v8c, v9c

from . import rules, spec

SETS = ("DEV", "CONF-S", "CONF-M")
DONE = ("completed_horizon", "completed_budget")


@dataclass
class Group:
    name: str
    cohort: str
    s: object                       # v10lib.stages.Setting
    seeds: tuple
    stress: str | None = None       # f13: name of the changed prompt mix

    @property
    def root(self):
        return self.s.root

    @property
    def key(self):
        return f"{self.name}:{self.cohort}"


@dataclass
class Policy:
    segments: list = field(default_factory=list)       # [(root, run_id, lo, hi, family or None, check at hi)]
    charges: list = field(default_factory=list)        # [(update, gpu_seconds or None)] paid when the run reaches it
    switch: int | None = None
    online: bool = True
    why: str | None = None                             # reason while it is not there yet
    note: str | None = None

    def run_at(self, u):
        return next(((r, i) for r, i, lo, hi, *_ in self.segments if lo < u <= hi), None)


def group_names():
    from v10lib.stages import GEMMA_COHORTS
    return [("DEV", c) for c in env.BANK_COHORTS] + [("CONF-S", c) for c in env.BANK_COHORTS] \
        + [("CONF-M", c) for c in (*env.LLAMA_COHORTS, *GEMMA_COHORTS)]


def stress_group(cohort, condition):
    g = group("DEV", cohort)
    return Group(f"STRESS-{condition}", cohort, g.s, tuple(spec.load()["stress"]["seeds"]), condition)


def group(name, cohort):
    from v10lib.stages import Setting, fresh_setting
    s = fresh_setting(cohort) if name == "CONF-S" else Setting(cohort)
    return Group(name, cohort, s, tuple(s.seeds))


def lookup(root, cohort, roles, seed, method, *, start=None, horizon=275):
    """Run id of a finished run (role, seed, method), None when there is none. Extensions of another run never count."""
    from switching import matrix as mx
    found = []
    for role in roles:
        for d in sorted((Path(root) / "runs").glob(f"{cohort}.{role}.s{seed}.{method}.*")):
            m = mx.manifest(root, d.name)
            if m is None or m["status"] not in DONE:
                continue
            t = m["task"]
            if t["horizon"] == horizon and not t["method"].get("extension_of") and (
                    start is None or t["parent"]["completed_update"] == start) and not t.get("budget_cap_gpu_seconds"):
                found.append(d.name)
    return found[0] if found else None


SEQ_ROLES = {"DEV": "v10_e2", "CONF-M": "v10_e2", "CONF-S": "v10_e3"}


def seq_run_id(g, seed):
    """The finished main arm of a seed under the current rule file."""
    from v10lib import rule, tasks
    from switching import matrix as mx
    sha = rule.load_rule()[1]
    if g.stress:
        return lookup(g.root, g.cohort, ("v11_f13",), seed, f"s3_{g.stress}")
    for d in sorted((g.root / "runs").glob(f"{g.cohort}.{SEQ_ROLES[g.name]}.s{seed}.seq.*")):
        m = mx.manifest(g.root, d.name)
        if m and m["status"] in DONE and tasks.run_rule(g.root, d.name) == sha:
            return d.name
    return None


def checks(root, run_id):
    from v10lib.engine import read_checks
    return [r for r in read_checks(Path(root) / "runs" / run_id) if r.get("kind") == "forward"]


def switch_of(root, run_id):
    return next((r["update"] for r in checks(root, run_id) if r["decision"] == "switch"), None)


def d_path(g, seed):
    """[(update, check record)] of eq. 3 along the whole Alignment path: recorded by the run or scored by e1."""
    from v10lib import stages as v10
    traj, _, _ = v10.saved_runs(g.s, seed)
    if traj is None:
        return []
    have = v10.recorded_checks(*traj)
    for u in range(g.s.P, g.s.H, g.s.every):
        if u not in have:
            r = v10.score_summary(g.s, seed, "alignment", u)
            if r is not None:
                have[u] = r["check"]
    return sorted(have.items())


def d19_path(g, seed):
    """[(update, D of eq. 19)] of the DEV trajectory, measured by the run itself."""
    if g.name != "DEV":
        return []
    return [(int(u), float(d)) for u, d in bank(g.cohort, seed).d_observations()[0]]


def alignment_run(g, seed):
    """(root, run id) of the finished Alignment run from the shared prefix."""
    if g.name == "DEV":
        b = bank(g.cohort, seed)
        return (v8c(g.cohort), b.traj["run_id"]) if b.traj and b.traj_complete else None
    if g.name == "CONF-M":
        from v10lib.stages import saved_runs
        run = saved_runs(g.s, seed)[0]
        return run if run and is_complete(*run) else None
    rid = lookup(g.root, g.cohort, ("test",), seed, "on_continued")
    return (g.root, rid) if rid else None


def prefix(g, seed):
    if g.name == "CONF-S":
        from v10lib.stages import fresh_parent
        if not is_complete(g.root, g.s.prefix_tasks[seed]["run_id"]):
            raise Blocked("waiting for the prefix of this seed")
        return fresh_parent(g.s, seed)
    return g.s.prefix(seed)


def _one(g, seed, roles, method, why, **kw):
    rid = lookup(g.root, g.cohort, roles, seed, method)
    if rid is None:
        return Policy(why=why)
    return Policy([(g.root, rid, g.s.P, g.s.H, None, False)], **kw)


def _bank_branch(g, seed, t, *, family=None):
    b = bank(g.cohort, seed)
    man = b.branches.get(("sr", t))
    if b.traj is None or man is None or man["status"] not in DONE:
        return Policy(why=f"no finished V8 branch at update {t}")
    head = [(v8c(g.cohort), b.traj["run_id"], g.s.P, t, family, family is not None)] if t > g.s.P else []
    return Policy([*head, (v8c(g.cohort), man["run_id"], t, g.s.H, None, False)], switch=t, online=False)


def policy(g, seed, name):
    """The runs of one policy, or a Policy whose `why` says what is missing."""
    H, P = g.s.H, g.s.P
    if g.stress and name == "C":
        return _one(g, seed, ("v11_f13",), f"c_{g.stress}", "no finished Cached run")
    if name == "A":
        run = alignment_run(g, seed)
        return Policy([(*run, P, H, None, False)]) if run else Policy(why="no finished Alignment run")
    if name == "C":
        if g.name == "DEV":
            return _bank_branch(g, seed, P)
        p = _one(g, seed, ("test",), "sr_early", "no finished Cached run") if g.name == "CONF-S" else \
            _one(g, seed, ("v9_x1", "v10_e2"), "bank_sr_t025", "no finished Cached run")
        return p
    if name == "R":
        return _one(g, seed, ("test",) if g.name == "CONF-S" else ("v9_x1", "v10_e2"), "uniform_early", "no finished Random run")
    if name == "F50":
        t = int(spec.load()["fixed_time"])
        if g.name == "DEV":
            return _bank_branch(g, seed, t)
        if g.name == "CONF-S":
            rid = lookup(g.root, g.cohort, ("test",), seed, f"fixed_sr_t{t:03d}")
            if rid:
                return Policy([(g.root, rid, P, H, None, False)], switch=t)
        run, rid = alignment_run(g, seed), lookup(g.root, g.cohort, ("v11_f1", "v9_x1"), seed, f"bank_sr_t{t:03d}", start=t)
        if not run or not rid:
            return Policy(why="no finished Fixed-50 run")
        return Policy([(*run, P, t, None, False), (g.root, rid, t, H, None, False)], switch=t)
    if name == "T19":
        if g.name == "DEV":
            obs = d19_path(g, seed)
            if len(obs) < 10:
                return Policy(why=f"{len(obs)} of 10 checks of eq. 19 recorded")
            t = rules.first(obs, rules.fires_t)
            from switching.methods import method
            family = method("srgc_current")["family"]
            if t is None:
                b = bank(g.cohort, seed)
                return Policy([(v8c(g.cohort), b.traj["run_id"], P, H, family, False)], online=False)
            return _bank_branch(g, seed, t, family=family)
        p = _one(g, seed, ("v11_f1",), "srgc_current", "no finished run with eq. 19")
        if not p.why:
            p.switch = _transition(g.root, p.segments[0][1])
        return p
    if name in ("S3", "T3", "N3", "B3"):
        rid = seq_run_id(g, seed) if name == "S3" else lookup(
            g.root, g.cohort, ("v11_f1", "v11_f6"), seed, name.lower())
        if rid is None:
            return Policy(why=f"no finished {name} run")
        return Policy([(g.root, rid, P, H, None, False)], switch=switch_of(g.root, rid))
    if name in ("REV", "REV monitor", "REF", "S3 refresh at switch", "S3 mixed difficulty", "F50 refresh"):
        from . import after
        return after.policy(g, seed, name)
    raise KeyError(name)


def _transition(root, run_id):
    from switching.common import read_jsonl
    at = None
    for p in sorted((Path(root) / "runs" / run_id / "attempts").glob("*/updates.jsonl")):
        for r in read_jsonl(p):
            if r.get("transition_update") is not None:
                at = int(r["transition_update"])
    return at


@lru_cache(maxsize=4096)
def _events(rdir, stamp):
    from switching.runner import run_events
    return run_events(Path(rdir))


def segment_cost(root, run_id, hi, *, family=None, check=False):
    """GPU-seconds of the algorithm part of a run up to update hi; None when any needed interval is unknown."""
    from switching import matrix as mx
    from switching.ledger import REQUIRED, component_totals, views
    rdir = Path(root) / "runs" / run_id
    files = list(rdir.glob("attempts/*/events.jsonl"))
    if not files:
        return None
    family = family or mx.manifest(root, run_id)["task"]["method"]["family"]
    events = _events(str(rdir), max(f.stat().st_mtime_ns for f in files))
    totals, missing = component_totals(events, max_update=hi, include_selection_at=hi if check else None)
    need = REQUIRED[family] - {"prefix", "cache_build"}
    if any(m.get("component") in need for m in missing) or not totals:
        return None
    return views(totals, family)["continuation_algorithm"]


def cost(p, u):
    """Continuation GPU-seconds of a policy when update u is finished (shared prefix and first cache not included)."""
    total = 0.0
    for root, rid, lo, hi, family, check in p.segments:
        if lo >= u:
            break
        c = segment_cost(root, rid, min(hi, u), family=family, check=check and u >= hi)
        if c is None:
            return None
        total += c
    for at, seconds in p.charges:
        if at < u:
            if seconds is None:
                return None
            total += seconds
    return total


def measured_seconds(folder):
    """GPU-seconds of a measurement task (every interval of its events file), None when unknown."""
    from switching.common import read_jsonl
    from switching.ledger import physical_gpu_seconds
    events = read_jsonl(Path(folder) / "events.jsonl")
    return physical_gpu_seconds(events)["gpu_seconds"] if events else None


def snapshot(p, u):
    """Parent record of the saved state of a policy at update u, or None."""
    from switching import matrix as mx
    run = p.run_at(u)
    return None if run is None else mx.parent_from_snapshot(run[0], run[1], u)


def frozen(path, make):
    """A write-once JSON file: read it, or build it with make() (which raises Blocked while something is missing)."""
    from switching.common import write_once_json
    path = Path(path)
    if not path.is_file():
        value = make()
        try:
            write_once_json(path, value)
        except ValueError:                 # another node wrote it a moment ago: that file counts
            if not path.is_file():
                raise
    return read_json(path)


def frozen_dir():
    return env.v9_root() / "frozen" / "v11"


def kappa(cohort):
    """Pass cost / Cached update cost, from the manuscript's cost table, else from finished baseline runs (Gemma)."""
    k = spec.load()["kappa"]
    row = k["reference_gpu_hours_seeds_5_9"].get(cohort)
    if row:
        return {"kappa": row["pass"] / (row["C"] / k["updates"]), "source": "cost table of the manuscript, seeds 5-9", **row}

    def make():
        from v9lib.costs import refresh_cost
        g = group("CONF-M", cohort)
        passes, updates = [], []
        for seed in g.seeds:
            a, c = policy(g, seed, "A"), policy(g, seed, "C")
            if a.why or c.why:
                raise Blocked(f"the cost ratio needs the finished Alignment and Cached runs of seed {seed}")
            passes.append(refresh_cost(a.segments[0][0], a.segments[0][1], g.s.P, g.s.H))
            updates.append(cost(c, g.s.H))
        if None in passes or None in updates:
            raise Blocked("the cost ratio needs measured costs of the Alignment and Cached runs")
        one = sum(passes) / len(passes)
        update = sum(updates) / len(updates) / (g.s.H - g.s.P)
        return {"kappa": one / update, "source": "finished Alignment and Cached runs, seeds 5-9", "pass": one / 3600,
                "C": update * k["updates"] / 3600}
    return frozen(v9c(cohort) / "frozen" / "v11_kappa.json", make)
