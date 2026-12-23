"""Protection of existing source, configuration and numerical evidence."""
import json
from pathlib import Path
import subprocess
import sys

import numpy
import openpnm
import scipy

from step11_baseline import ROOT, BASE, sha

DEST = ROOT / "tmp/step12ab"
NOTEBOOKS = ("structured_openpnm_workflow.ipynb", "structured_openpnm_2d_diagnostics.ipynb")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def check():
    protected = read(DEST / "baseline.json")["files"]
    changed = [p for p, h in protected.items() if sha(ROOT / p) != h]
    if set(changed) - set(NOTEBOOKS):
        raise AssertionError(f"Unexpected protected changes: {changed}")
    return {"checked": len(protected), "unchanged": len(protected)-len(changed), "notebooks": changed}


if __name__ == "__main__":
    target = DEST/"baseline.json"
    assert not target.exists(), "Step 12 baseline already exists"
    prior = read(ROOT/"tmp/step11/reproducibility_manifest.json")
    files = {ROOT/p for p in prior["entries"]}
    files.update(p for p in BASE.rglob("*") if p.is_file())
    files.update((ROOT/"tmp/step11/reproducibility_manifest.json", ROOT/"tmp/step11/final_acceptance.log"))
    hashes = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
    assert all(hashes[p]==item["sha256"] for p,item in prior["entries"].items())
    for name in NOTEBOOKS:
        (DEST/("before_"+name)).write_bytes((ROOT/name).read_bytes())
    write(target,{"head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  "python":sys.executable,"openpnm":openpnm.__version__,"numpy":numpy.__version__,
                  "scipy":scipy.__version__,"files":hashes})
    print(check())

