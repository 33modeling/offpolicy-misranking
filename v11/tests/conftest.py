import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("V8_CODE_ROOT", str(REPO))
for p in (REPO / "v11", REPO / "v10", REPO / "v10" / "tests", REPO / "v9", REPO / "v8" / "experiments", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
