"""Two JSON read/write helpers, so `train_rm.py` has no dependency outside this repository.

`train_rm.py` originally imported these from a larger private package that is **not** part of this
repository.  Both functions are generic file I/O with no logic specific to that package, so they are
inlined here verbatim rather than making a self-contained reward-model trainer depend on it.
"""
import json
import os


def read_jsonl(path):
    """One JSON object per line; blank lines and `//` comments are skipped."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("//"):
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):
    """Write `obj` as UTF-8 JSON, creating the parent directory if needed.  Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    return path
