#!/usr/bin/env python3
"""Make the V9 paper tables (.tex) on the PC from the text the cluster sends.

The cluster writes no LaTeX (12-20): `run.sh collect` writes each table as paper/<name>.txt (one line per row, cells
joined by " | ", a line of dashes for a rule, "# ..." for notes, "pending" for an unmeasured cell). This script reads
those tables from either an export file of `sh v9/export_text.sh` (v9-results-<node>-<time>.txt) or a paper/ folder,
and writes <out dir>/<name>.tex (booktabs tabular; first column left, the others right).

  python3 v9/make_tex.py v9-results-node-20261220-2300.txt <paper repo>/v9/overleaf/tables
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v9lib.plaintext import plain  # noqa: E402  (also cleans exports from before 12-21)

RULE = "-" * 40
FILE = re.compile(r"^===== (?:FILE paper/)?(?P<name>[^ /]+)\.txt( |$)")   # export_text.sh header or "===== <name>.txt ====="
HEADER = "% made by v9/make_tex.py from the cluster text export; do not edit by hand\n" \
         "\\providecommand{\\pending}[1]{\\textcolor{red}{pending}}\n"


def tables_from(source):
    source = Path(source)
    if source.is_dir():
        return {p.stem: p.read_text(encoding="utf-8") for p in sorted(source.glob("*.txt"))}
    tables, name, body = {}, None, []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("===== "):
            if name:
                tables[name] = "\n".join(body)
            m = FILE.match(line)
            name, body = (m["name"], []) if m else (None, [])
            continue
        if name:
            body.append(line)
    if name:                                                        # the last table (no header after it)
        tables[name] = "\n".join(body)
    if not tables:
        raise SystemExit(f"[make-tex] {source}: no paper/<name>.txt tables in this file")
    return tables


def cell(text, tag):
    text = plain(text).strip()
    if text == "pending":
        return f"\\pending{{{tag}}}"
    text = re.sub(r"([_#&^])", r"\\\1", text).replace("%", "\\%").replace("±", "$\\pm$").replace("–", "--")
    return re.sub(r"(?<=[A-Za-z])-(?=[A-Z])", "$-$", text)       # Staged-SR -> Staged$-$SR


def to_tex(name, text):
    tag = name.split("_")[0].upper()
    rows = [line for line in text.splitlines() if line.strip()]
    width = max((line.count(" | ") + 1 for line in rows if not line.startswith(("#", RULE))), default=1)
    out = [HEADER]
    out += ["% " + line[2:] for line in rows if line.startswith("# ")][:1]
    out += [f"\\begin{{tabular}}{{l{'r' * (width - 1)}}}", "\\toprule"]
    rules = 0
    for line in rows:
        if line.startswith("# "):
            continue
        if line == RULE:
            rules += 1
            if rules not in (1,):                                   # first rule = \toprule (already written)
                out.append("\\midrule" if rules < sum(r == RULE for r in rows) else "\\bottomrule")
            continue
        out.append(" & ".join(cell(c, tag) for c in line.split(" | ")) + " \\\\")
    if out[-1] != "\\bottomrule":
        out.append("\\bottomrule")
    out += ["\\end{tabular}"] + ["% " + line[2:] for line in rows if line.startswith("# ")][1:] + [""]
    return "\n".join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    tables = tables_from(argv[0])
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, text in sorted(tables.items()):
        (out / f"{name}.tex").write_text(to_tex(name, text), encoding="utf-8")
    print(f"[make-tex] {len(tables)} tables -> {out}")


if __name__ == "__main__":
    main()
