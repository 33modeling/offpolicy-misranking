"""Did the files this worker was started from change (git pull in the shared checkout)? A task's processes read them again
from the checkout, so they would run other code than the worker that planned the task. The worker compares before every
task and then starts itself again from the new files; a task compares once more and ends with 75 (nothing counted).
The hash is over file contents: a pull that changes only documents, tests or results changes nothing here."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

ENV = "V9_SOURCE_SHA"
REPO = Path(__file__).resolve().parents[2]
FOLDERS = ("v8/experiments", "v9", "v10", "v11", "scripts", "srgc_rebuttal")
SKIP = {"tests", "__pycache__", "fake", "bench_data", "inputs"}


def _unread(exc):
    """os.walk leaves out a folder it cannot list: a stale handle would look like removed files, and the worker restart."""
    if not isinstance(exc, FileNotFoundError):
        raise exc


def files(repo=REPO):
    out = []
    for name in FOLDERS:
        for folder, dirs, names in os.walk(Path(repo) / name, onerror=_unread):
            dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")]
            out += [os.path.join(folder, n) for n in names if n.endswith(".py")
                    or n.endswith(".json") and os.path.basename(folder) in ("frozen", "configs")]
    return sorted(out)


def stamp(repo=REPO):
    """Cheap: names, sizes and times. Equal stamps mean equal files."""
    return tuple((p, s.st_size, s.st_mtime_ns) for p in files(repo) for s in [os.stat(p)])


def digest(repo=REPO):
    h = hashlib.sha256()
    for p in files(repo):
        with open(p, "rb") as fh:
            h.update(os.path.relpath(p, repo).encode() + b"\0" + hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


class Source:
    """The files as they were when the worker started."""

    def __init__(self, repo=REPO):
        self.repo, self.stamp, self.sha = repo, stamp(repo), digest(repo)

    def changed(self):
        try:
            now = stamp(self.repo)
            if now == self.stamp:
                return False
            if digest(self.repo) != self.sha:
                return True
            self.stamp = now
            return False
        except FileNotFoundError:
            return True          # a pull is replacing files at this moment
        except OSError:
            return False         # the volume does not answer: says nothing about the files


def child_is_current(repo=REPO):
    """In a task: False when the checkout holds other files than its worker was started from."""
    want = os.environ.get(ENV)
    if not want:
        return True              # started by hand or by a worker of older code
    try:
        return digest(repo) == want
    except FileNotFoundError:
        return False
