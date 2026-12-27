"""switch-v11 part of the report: paper/v11_report.txt, paper/v11_report.json and the record files of paper/v11/."""

from __future__ import annotations

import json


def write_report():
    from switching.common import atomic_write_json, atomic_write_text, utc_now
    from v9lib import env
    from . import analysis, outputs, spec
    analysis.forget()
    paper, res = env.v9_root() / "paper", {}
    paper.mkdir(parents=True, exist_ok=True)
    L = ["switch-v11 results (experiments of the plan of 2026-12-27)", f"generated {utc_now()}", f"spec v11/frozen/spec.json sha256 {spec.sha()}",
         "Policies: A Alignment, C Cached, R Random, F50 Cached after update 50, T19 rule of the trainer on eq. 19, S3 the main rule (seq), T3 / N3 the older rules on eq. 3,",
         "B3 budget-aware, REV one return, REF one cache refresh. Sets: DEV (OLMo, Qwen, seeds 5-9), CONF-S (the same, seeds 10-14), CONF-M (Llama, Gemma, seeds 5-9).",
         "[a, b] is a two-sided 95% paired-t interval over training seeds. DEV, E06, E09 and E11 to E16 are exploratory: they carry no verdict."]
    for name, fn in analysis.SECTIONS:
        try:
            L += fn(res)
        except Exception as exc:  # noqa: BLE001 - one section must not take the others with it
            L += ["", f"{name}: section not written: {type(exc).__name__}: {exc}"]
    try:
        L += ["", "Record files in paper/v11/: " + ", ".join(outputs.write_all(paper / "v11", res))]
    except Exception as exc:  # noqa: BLE001
        L += ["", f"record files not written: {type(exc).__name__}: {exc}"]
    res.pop("_branches", None)
    atomic_write_json(paper / "v11_report.json", json.loads(json.dumps(_plain(res), default=str)))
    atomic_write_text(paper / "v11_report.txt", "\n".join(L) + "\n")
    return paper / "v11_report.txt"


def _plain(x):
    """Keys as text (seeds, updates and settings are not all strings)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item") and not hasattr(x, "__len__"):
        return x.item()
    return x
