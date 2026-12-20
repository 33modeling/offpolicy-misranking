#!/usr/bin/env python3
"""Make the V9 paper tables (.tex) on the PC from what the cluster exported.

The cluster writes no .tex (12-20): `run.sh collect` writes each table as paper/<name>.txt (plain text) and keeps the
LaTeX sources in paper/tables.json. This script reads tables.json from either
  - an export file of `sh v9/export_text.sh` (v9-results-<node>-<time>.txt), or
  - a paper/ folder (or tables.json itself),
and writes every table as <out dir>/<name>.tex.

  python3 v9/make_tex.py v9-results-node-20261220-2300.txt overleaf/tables
"""
import json
import sys
from pathlib import Path

HEADER = "===== FILE paper/tables.json "


def tables_from(source):
    source = Path(source)
    if source.is_dir():
        source = source / "tables.json"
    text = source.read_text(encoding="utf-8")
    if source.suffix == ".json":
        return json.loads(text)["tables"]
    lines = text.splitlines()
    start = next((k for k, line in enumerate(lines) if line.startswith(HEADER)), None)
    if start is None:
        raise SystemExit(f"[make-tex] {source}: no paper/tables.json section (export made by older code?)")
    body = []
    for line in lines[start + 1:]:
        if line.startswith("===== "):
            break
        body.append(line)
    return json.loads("\n".join(body))["tables"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    tables = tables_from(argv[0])
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, tex in sorted(tables.items()):
        if not name.endswith(".tex") or "/" in name:
            raise SystemExit(f"[make-tex] unexpected table name {name!r}")
        (out / name).write_text(tex, encoding="utf-8")
    print(f"[make-tex] {len(tables)} tables -> {out}")


if __name__ == "__main__":
    main()
