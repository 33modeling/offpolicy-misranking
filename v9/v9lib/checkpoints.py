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
import time

from . import rank_runtime
from . import h100_recovery as rec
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
        self.intent = self.folder / "next-write.json"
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
        row = {**self.identity, "settings": self.settings, "entries": entries, "retired": list(obsolete)}
        rec.io_retry(lambda: atomic_write_json(self.index, dict(row, checksum=sha256_json(row))))
        self.entries = entries
        rec.io_retry(lambda: _link(self._file(entries[0]), self.latest))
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

    def _prepared_file(self, entry):
        """Under the run lock, handle a kill before or after V8's atomic rename."""
        path = self._file(entry)
        if path.exists():
            return rec.io_retry(lambda: sha256_file(path)) == entry["sha256"]
        # Only a file named for the expected digest and V8's exact UUID layout
        # belongs to this write. Never remove unrelated or committed files.
        for temp in path.parent.glob(f".{path.name}.*.tmp"):
            if not re.fullmatch(rf"\.{re.escape(path.name)}\.[a-f0-9]{{32}}\.tmp", temp.name):
                continue
            if rec.io_retry(lambda: sha256_file(temp)) == entry["sha256"]:
                os.replace(temp, path)
                return True
            temp.unlink(missing_ok=True)
        return False

    def _recover_intent(self, previous):
        """Adopt a complete write only for the exact prior generation."""
        if not self.intent.is_file():
            return None
        intent = rec.io_retry(lambda: read_json(self.intent))
        if intent.pop("checksum", None) != sha256_json(intent) or intent["settings"] != self.settings:
            raise ValueError(f"invalid checkpoint intent: {self.intent}")
        if any(intent[k] != v for k, v in self.identity.items()):
            raise runner.ConfigChanged(f"checkpoint intent identity differs: {self.intent}")
        entry = intent["next"]
        self._verify_step(entry["step"])
        if previous and previous[0] == entry:
            return None  # published the index and died before clearing the intent
        if previous != intent["previous"] or not previous or previous[0]["step"] > entry["step"]:
            raise ValueError(f"checkpoint intent conflicts with index: {self.intent}")
        return entry if self._prepared_file(entry) else None

    def recover(self):
        manifest = self.latest.parent / "manifest.json"
        if not manifest.exists() and not self.index.exists() and not self.latest.exists():
            return
        m = rec.io_retry(lambda: read_json(manifest))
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
            if ("checksum" in first and first.pop("checksum") != sha256_json(first)) or first["settings"] != self.settings:
                raise ValueError(f"invalid first checkpoint: {self.pending}")
            self._verify_step(first["entries"][0]["step"])
            if self._prepared_file(first["entries"][0]):
                os.replace(self.pending, self.index)
            elif not self.latest.exists():
                return  # killed before the first blob was written
        if self.index.exists():
            index = rec.io_retry(lambda: read_json(self.index))
            if "checksum" in index and index.pop("checksum") != sha256_json(index):
                raise ValueError(f"damaged checkpoint index: {self.index}")
            if any(index.get(k) != v for k, v in self.identity.items()):
                raise runner.ConfigChanged(f"resume identity differs: {self.index}")
            if index["settings"] != self.settings:
                raise runner.ConfigChanged(f"resume settings differ: {self.index}")
            prepared = self._recover_intent(index["entries"])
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
            if not valid and not prepared:
                raise ValueError(f"no verified resume point; preserving files in {self.folder}")
            if len(valid) > 2 or len(valid) == 2 and valid[0]["step"] <= valid[1]["step"]:
                raise ValueError(f"out-of-order checkpoints: {self.index}")
            if prepared:
                self.entries = valid
                self._rotate(prepared)
            else:
                self._publish(valid, index.get("retired", []))
            self.intent.unlink(missing_ok=True)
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
            first = {**self.identity, "settings": self.settings, "entries": [entry]}
            rec.io_retry(lambda: atomic_write_json(self.pending, dict(first, checksum=sha256_json(first))))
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
        started = time.monotonic()
        data = snapshots.dumps(payload)
        size = len(data)
        entry = {"sha256": sha256_bytes(data), "step": step}
        path = self._file(entry)
        if not self.entries:
            first = {**self.identity, "settings": self.settings, "entries": [entry]}
            rec.io_retry(lambda: atomic_write_json(self.pending, dict(first, checksum=sha256_json(first))))
        else:
            intent = {**self.identity, "settings": self.settings, "previous": self.entries, "next": entry}
            rec.io_retry(lambda: atomic_write_json(self.intent, dict(intent, checksum=sha256_json(intent))))
        rec.io_retry(lambda: atomic_write_bytes(path, data))
        del data
        if rec.io_retry(lambda: sha256_file(path)) != entry["sha256"]:
            raise OSError(f"checkpoint readback mismatch: {path}")
        self._rotate(entry)
        self.intent.unlink(missing_ok=True)
        print(f"V9_SAVE_COST {time.monotonic() - started:.6f} {size}", flush=True)

    def _rotate(self, entry):
        step = entry["step"]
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

        load, restore = snapshots.load, snapshots.restore_rng

        def load_latest(path, *args, **kwargs):
            payload = load(path, *args, **kwargs)
            if Path(path) == resume.latest:
                return rank_runtime.local_rng(payload, snapshots.torch)
            return payload

        def restore_local(state):
            if "rank_local" in state:
                return rank_runtime.restore(snapshots.torch, state["rank_local"])
            return restore(state)

        last_saved = None

        def guarded_save(context, engine, latest):
            nonlocal last_saved
            if latest != resume.latest:
                raise ValueError(f"unexpected resume path {latest}")
            with runner.critical():
                # V8 calls save twice at a completed endpoint. All ranks take the
                # same path. A repeated endpoint needs no extra serialization.
                if last_saved == engine.step:
                    return
                states = rank_runtime.gather_rng(snapshots.torch)

                def write():
                    payload = runner._payload(engine)
                    if states is not None:
                        payload["rank_rng"] = states
                    resume.save(payload)
                context.primary(write)
                last_saved = engine.step
                if runner.ACTIVE:
                    runner.ACTIVE["saved_update"] = engine.step
                if context.is_primary:
                    progress(engine.step, resume.limit, stage="train", saved=True)

        runner._save_latest = guarded_save
        snapshots.load, snapshots.restore_rng = load_latest, restore_local
        try:
            return execute(task, ctx, rdir)
        finally:
            snapshots.load, snapshots.restore_rng = load, restore
            runner._save_latest = save

    runner._execute_train = locked
    try:
        yield
    finally:
        runner._execute_train = execute
