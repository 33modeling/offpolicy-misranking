"""Where a rank ended with a Python error, for the failure record and the report (v9/child.py installs this).

The worker keeps the last error line of a task (orchestrate.ERROR_LINE) and the report the last 50 log lines. With
TORCH_SHOW_CPP_STACKTRACES=1 a CUDA error is followed by about 70 lines of C++ frames, so both lost the Python place:
for "RegisterCUDA_0.cpp:...: SymIntArrayRef expected to contain only concrete integers" (V8-093) that place is the
only thing that names the operator. After the usual traceback the rank therefore
- writes $SRGC_PROGRESS_DIR/rank-<r>-error.json: full traceback, node, torch and CUDA version (`stage` and `updated`
  as in rank-<r>.json, so the report prints it with the last record of each rank);
- keeps the memory figures of a CUDA error (v8_task_entry.retain_cuda_failure, which starts no CUDA operation);
- prints one last line "<Type>: <message> at f (file:line) <- g (file:line)", which the worker keeps.
Output only: the exception, the exit code and the retry rules stay as they are. SystemExit (75 = resumable) and
KeyboardInterrupt are left alone."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import traceback

KEPT_CHARS = 300        # what the worker keeps of the line (orchestrate._run_child)
FRAMES = 3
TRACEBACK_CHARS = 40000


def summary(exc):
    """'<Type>: <first message line> at <innermost frame> <- <its caller> ...' in one line.

    The message gets what the place leaves of the worker's limit. An out-of-memory message stays whole, before the
    place: its figures (memory of this and of other processes) are what the record is for."""
    text = (str(exc).strip().splitlines() or [""])[0]
    name = type(exc).__name__
    frames = [f"{f.name} ({'/'.join(Path(f.filename).parts[-2:])}:{f.lineno})"
              for f in reversed(traceback.extract_tb(exc.__traceback__)[-FRAMES:])]
    place = f" at {' <- '.join(frames)}" if frames else ""
    if "out of memory" not in text.lower():
        text = text[:max(60, KEPT_CHARS - len(name) - 2 - len(place))]
    return f"{name}: {text}{place}"


def keep(exc):
    """Write the record. Returns its path, or None without a progress folder."""
    directory = os.environ.get("SRGC_PROGRESS_DIR")
    if not directory:
        return None
    rank = os.environ.get("RANK", "0")
    record = {"stage": summary(exc), "updated": time.time(), "rank": int(rank), "host": os.uname().nodename,
              "attempt": os.environ.get("V8_FAILURE_TOKEN"),
              "traceback": "".join(traceback.format_exception(exc))[:TRACEBACK_CHARS]}
    torch = sys.modules.get("torch")
    if torch is not None:
        record.update(torch=str(torch.__version__), cuda=torch.version.cuda)
    path = Path(directory) / f"rank-{rank}-error.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record) + "\n")
    os.replace(temporary, path)
    entry = sys.modules.get("v8_task_entry")
    if entry is not None:
        entry.retain_cuda_failure(exc)
    return path


def install():
    """The interpreter calls sys.excepthook after the error left main(); torchrun sees the same exit code 1."""
    previous = sys.excepthook

    def hook(kind, exc, tb):
        previous(kind, exc, tb)
        if not isinstance(exc, Exception):
            return
        try:
            keep(exc)
        except Exception as error:  # noqa: BLE001 - a record that cannot be written must not hide the error
            print(f"cannot keep the error record: {type(error).__name__} {error}", file=sys.stderr, flush=True)
        sys.stderr.write(summary(exc) + "\n")   # last: the worker keeps the last error line
        sys.stderr.flush()
    sys.excepthook = hook
