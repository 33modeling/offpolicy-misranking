"""The frozen settings of switch-v11 (v11/frozen/spec.json). Changing a value changes the run ids that use it."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

SPEC_PATH = Path(__file__).resolve().parents[1] / "frozen" / "spec.json"


@lru_cache(maxsize=1)
def _load():
    data = SPEC_PATH.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def load():
    return _load()[0]


def sha():
    return _load()[1]
