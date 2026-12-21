"""Child process of v9lib.bounded_verify: runs the math verifier, one JSON line in, one JSON line out.

The first line names the verifier (module, function, source file) and the parent's sys.path, so the pinned
math-verify bundle the parent attached is the one used here. Every later line is {"record": ..., "response": ...}
and is answered with {"reward": float} or {"error": "..."}.
"""

import importlib
import importlib.util
import json
import sys


def load(spec):
    sys.path[:] = list(spec["sys_path"])
    try:
        module = importlib.import_module(spec["module"])
        if hasattr(module, spec["name"]):
            return getattr(module, spec["name"])
    except Exception:  # noqa: BLE001 - a module loaded from a file path is not importable by name
        pass
    if not spec.get("file"):
        raise ImportError(f"verifier {spec['module']}:{spec['name']} cannot be loaded in the worker")
    loader = importlib.util.spec_from_file_location("_v9_bounded_" + spec["module"].replace(".", "_"), spec["file"])
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return getattr(module, spec["name"])


def main():
    out = sys.stdout
    sys.stdout = sys.stderr      # a print inside the verifier must not break the reply channel
    fn = load(json.loads(sys.stdin.readline()))
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()
    for line in sys.stdin:
        job = json.loads(line)
        try:
            reply = {"reward": float(fn(job["record"], job["response"]))}
        except Exception as exc:  # noqa: BLE001 - reported to the parent, which raises it there
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
