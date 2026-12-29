"""Two verified resume points for switch-v9/v10. Only rank 0, under V8's execution lock.

The atomic index is authoritative. latest.pt stays V8-readable, normally a hard
link to its first entry. A kill between publishing the index and replacing that
link is repaired on the next start. Retained scientific snapshots are never pruned.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil

from switching import runner, snapshots
from switching.common import atomic_write_bytes, atomic_write_json, read_json, sha256_bytes, sha256_file, sha256_json


def _link(src, dst):
    if dst.exists() and src.samefile(dst):
        return
    temp = dst.with_suffix(".pt.linking")
    temp.unlink(missing_ok=True)
    try:
        try:
            os.link(src, temp)
        except OSError:   # shared filesystems without hard links
            shutil.copyfile(src, temp)
            if sha256_file(temp) != sha256_file(src):
                raise OSError(f"incomplete checkpoint copy: {temp}")
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)


def _settings(task):
    # The inherited V8 config hash omits switch-v10's rule block.
    return sha256_json({k: task.get(k) for k in (
        "training_seed", "method", "method_id", "plan_overrides", "learning_rate_override",
        "horizon", "hard_cap", "budget_cap_gpu_seconds", "cost_offset_gpu_seconds")})


class Resume:
    def __init__(self, rdir, task):
        self.folder = Path(rdir) / "resume-v9"
        self.index = self.folder / "checkpoints.json"
        self.pending = self.folder / "first-write.json"
        self.latest = Path(rdir) / "latest.pt"
        self.identity = {key: task[key] for key in ("run_id", "config_hash")}
        self.settings = _settings(task)
        self.start = task["parent"]["completed_update"] or 0
        self.limit = task.get("hard_cap") or task["horizon"]
        self.entries = []

    def _file(self, entry):
        if not re.fullmatch("[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("invalid checkpoint digest")
        return self.folder / (entry["sha256"] + ".pt")

    def _verify_step(self, step):
        if type(step) is not int or not self.start <= step <= self.limit:
            raise ValueError(f"checkpoint step {step} outside the task limits")

    def _publish(self, entries, obsolete=()):
        # At most one superseded generation. Its name is recorded in case of
        # SIGKILL between publication and unlink. Never sweep unrelated files.
        atomic_write_json(self.index, {**self.identity, "settings": self.settings,
                                       "entries": entries, "retired": list(obsolete)})
        self.entries = entries
        _link(self._file(entries[0]), self.latest)
        for row in obsolete:
            if row not in entries:
                self._file(row).unlink(missing_ok=True)

    def _retained(self, step):
        # Replaying an already indexed update would append a different wall-time
        # cost for the same immutable key. Restore the measured point itself.
        row = runner._snapshot_index(self.latest.parent).get(step)
        if not row:
            return None
        source = self.latest.parent / "snapshots" / f"step-{step:06d}.pt"
        if self.latest.parent / row["path"] != source:
            raise ValueError(f"unexpected retained checkpoint path for update {step}")
        entry = {"sha256": row["sha256"], "step": step}
        data = source.read_bytes()
        if sha256_bytes(data) != entry["sha256"] or snapshots.loads(data)["engine"]["step"] != step:
            raise ValueError(f"damaged retained checkpoint: {source}")
        # Never hardlink immutable research data to the mutable V8 compatibility file.
        path = self._file(entry)
        atomic_write_bytes(path, data)
        if sha256_file(path) != entry["sha256"]:
            raise OSError(f"retained checkpoint copy failed: {path}")
        return entry

    def recover(self):
        manifest = self.latest.parent / "manifest.json"
        if not manifest.exists() and not self.index.exists() and not self.latest.exists():
            return
        m = read_json(manifest)
        if any(m.get(k) != v for k, v in self.identity.items()):
            raise runner.ConfigChanged(f"resume identity differs: {manifest}")
        if _settings(m["task"]) != self.settings:
            raise runner.ConfigChanged(f"resume settings differ: {manifest}")
        if m["status"] in runner.TERMINAL:
            return
        if not self.index.exists() and self.pending.is_file():
            first = read_json(self.pending)
            if any(first.get(k) != v for k, v in self.identity.items()):
                raise runner.ConfigChanged(f"resume identity differs: {self.pending}")
            if self._file(first["entries"][0]).exists():
                os.replace(self.pending, self.index)
            elif not self.latest.exists():
                return  # killed before the first blob was written
        if self.index.exists():
            index = read_json(self.index)
            if any(index.get(k) != v for k, v in self.identity.items()):
                raise runner.ConfigChanged(f"resume identity differs: {self.index}")
            if index["settings"] != self.settings:
                raise runner.ConfigChanged(f"resume settings differ: {self.index}")
            valid = []
            for entry in index["entries"]:
                self._verify_step(entry["step"])
                path = self._file(entry)
                if path.is_file() and sha256_file(path) == entry["sha256"]:
                    valid.append(entry)
                elif self.latest.is_file() and sha256_file(self.latest) == entry["sha256"]:
                    _link(self.latest, path)
                    valid.append(entry)
                else:
                    print(f"V9 rejected damaged checkpoint at update {entry['step']}: {path}", flush=True)
                    restored = self._retained(entry["step"])
                    if restored:
                        valid.append(restored)
            if not valid:
                raise ValueError(f"no verified resume point; preserving files in {self.folder}")
            if len(valid) > 2 or len(valid) == 2 and valid[0]["step"] <= valid[1]["step"]:
                raise ValueError(f"out-of-order checkpoints: {self.index}")
            self._publish(valid, index.get("retired", []))
        elif self.latest.exists():
            if any(self.folder.glob("*.pt")):
                raise ValueError(f"missing checkpoint index: {self.folder}")
            # A pre-upgrade run has no stored digest. Adopt its complete V8 payload
            # only under a matching manifest, before replacing any of its bytes.
            payload = snapshots.load(self.latest)
            step = payload["engine"]["step"]
            self._verify_step(step)
            if "backend" not in payload["engine"] or not payload.get("rng"):
                raise ValueError(f"legacy checkpoint incomplete: {self.latest}")
            entry = {"sha256": sha256_file(self.latest), "step": step}
            atomic_write_json(self.pending, {**self.identity, "settings": self.settings, "entries": [entry]})
            _link(self.latest, self._file(entry))
            self._publish([entry])
            self.pending.unlink(missing_ok=True)
        elif any(self.folder.glob("*.pt")):
            raise ValueError(f"missing checkpoint index: {self.folder}")

    def save(self, payload):
        step = payload["engine"]["step"]
        self._verify_step(step)
        if self.entries and self.entries[0]["step"] > step:
            raise ValueError("refusing to overwrite a later checkpoint")
        data = snapshots.dumps(payload)
        entry = {"sha256": sha256_bytes(data), "step": step}
        path = self._file(entry)
        if not self.entries:
            atomic_write_json(self.pending, {**self.identity, "settings": self.settings, "entries": [entry]})
        atomic_write_bytes(path, data)
        del data
        if sha256_file(path) != entry["sha256"]:
            raise OSError(f"checkpoint readback mismatch: {path}")
        old = self.entries
        # A duplicate final save must not evict the preceding distinct update.
        kept = [entry] + [r for r in old if r["step"] < step][:1]
        self._publish(kept, [r for r in old if r not in kept])
        if not old:
            self.pending.unlink(missing_ok=True)


@contextmanager
def protected_training(progress):
    """Adapt the frozen runner only for this task in this single-task process."""
    execute, save = runner._execute_train, runner._save_latest

    def locked(task, ctx, rdir):
        resume = Resume(rdir, task)
        ctx.primary(resume.recover)  # after acquisition, before any rank opens latest.pt

        def guarded_save(context, engine, latest):
            if latest != resume.latest:
                raise ValueError(f"unexpected resume path {latest}")
            with runner.critical():
                # State capture may contain RNG from this rank. As in V8, only rank 0 persists it.
                context.primary(lambda: resume.save(runner._payload(engine)))
                if runner.ACTIVE:
                    runner.ACTIVE["saved_update"] = engine.step
                if context.is_primary:
                    progress(engine.step, resume.limit, stage="train", saved=True)

        runner._save_latest = guarded_save
        try:
            return execute(task, ctx, rdir)
        finally:
            runner._save_latest = save

    runner._execute_train = locked
    try:
        yield
    finally:
        runner._execute_train = execute
