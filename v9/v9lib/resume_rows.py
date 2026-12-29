"""The generation seed includes the rank that processed the prompt."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def scope(backend, directory, ids, experiment):
    """Include the actual inputs and generation settings, without recording any question text."""
    records = getattr(backend, "records", {})
    settings = {k: getattr(backend, k, None) for k in
                ("max_new_tokens", "projection_dim", "projection_seed", "logprob_micro_batch", "logit_chunk_tokens")}
    return digest([Path(directory).name, experiment, settings, [(p, records.get(p)) for p in ids]])


def seal(row, context, rank, world):
    return dict(row, context=context, checksum=digest([context, rank, world, row]))


def read_lines(path):
    """Decode separately so a torn multibyte character cannot hide earlier rows."""
    rows = []
    try:
        with open(path, "rb") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except FileNotFoundError:
        pass
    return rows


def finite(x):
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except OverflowError:
        return False


def matching(directory, rank, world, ids, context, field, validate, *, local=None):
    """Read only this rank's files. A prompt must belong to that rank in both partitions.

    A legacy row lacks the experiment checksum. It is still readable in its original file but
    cannot be moved to another layout. An ambiguous key is regenerated, never charged twice.
    """
    positions = {p: i for i, p in enumerate(ids) if i % world == rank}
    payload = "rewards" if field == "question" else "value"
    files = {}
    for path in Path(directory).glob(f"rank{rank}of*.jsonl"):
        match = re.fullmatch(rf"rank{rank}of([1-9][0-9]{{0,8}})\.jsonl", path.name)
        if match and int(match[1]) > rank:
            files[int(match[1])] = path
    if local is not None:
        files[world] = None
    found, conflicts = {}, set()
    for size in sorted(files, key=lambda n: (n != world, n)):
        rows = local if files[size] is None else read_lines(files[size])
        for row in rows:
            p = row.get(field)
            if not isinstance(p, str) or p not in positions or positions[p] % size != rank:
                continue
            if "context" in row or "checksum" in row:
                if row.get("context") != context:
                    continue
                plain = {k: v for k, v in row.items() if k not in ("context", "checksum")}
                try:
                    if seal(plain, context, rank, size)["checksum"] != row.get("checksum"):
                        continue
                except (ValueError, TypeError, RecursionError):
                    continue
            elif size != world:
                continue
            if not validate(row):
                continue
            if p not in found:
                found[p] = (size, row)
            elif found[p][1][payload] != row[payload]:
                conflicts.add(p)
    return {p: pair for p, pair in found.items() if p not in conflicts}
