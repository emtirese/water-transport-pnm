"""Capture and verify the accepted Step 12a/b baseline without modifying it."""
from pathlib import Path
import sys
import json

import numpy
import openpnm
import scipy

from step12ab_baseline import ROOT, BASE, read, write, sha

DEST = ROOT / "tmp/step12c_pre"
PRIOR = ROOT / "tmp/step12ab/reproducibility_manifest.json"


def capture():
    path = DEST/"baseline.json"
    assert not path.exists()
    prior = read(PRIOR)["entries"]
    paths = set(prior) | {p.relative_to(ROOT).as_posix() for p in BASE.rglob("*")
                         if p.is_file() and "step12c_pre" not in p.parts}
    paths.add(PRIOR.relative_to(ROOT).as_posix())
    hashes = {p:sha(ROOT/p) for p in sorted(paths)}
    assert all(hashes[p]==v["sha256"] for p,v in prior.items())
    write(path,{"head":(DEST/"head.txt").read_text(encoding="utf-8-sig").strip(),
                "environment":{"python":sys.executable,"openpnm":openpnm.__version__,
                               "numpy":numpy.__version__,"scipy":scipy.__version__},"files":hashes})


def check():
    before = read(DEST/"baseline.json")["files"]
    changed = []
    for path, digest in before.items():
        try:
            if sha(ROOT/path)==digest:
                continue
        except FileNotFoundError:
            pass
        changed.append(path)
    if changed:
        raise AssertionError(f"Unexpected protected changes: {changed}")
    return {"protected":len(before),"changed":changed}


if __name__=="__main__":
    if sys.argv[1:]==["capture"]:
        capture()
    print(check())

