"""Record and check exact pre-Step-11 file identities."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tmp/step11"
BASE = ROOT / "outputs/structured_main/manual_reference_case"


def sha(path):
    path = Path(path).resolve()
    return hashlib.sha256(Path("\\\\?\\" + str(path)).read_bytes()).hexdigest()


def baseline():
    return json.loads((DEST / "baseline.json").read_text(encoding="utf-8"))


def check():
    files = baseline()
    changed = [p for p, digest in files.items() if sha(ROOT / p) != digest]
    permitted = {"structured_openpnm_workflow.ipynb", "structured_openpnm_2d_diagnostics.ipynb"}
    if set(changed) - permitted:
        raise AssertionError(f"Unexpected protected changes: {changed}")
    return {"checked": len(files), "unchanged": len(files) - len(changed), "notebooks_extended": changed}


if __name__ == "__main__":
    if sys.argv[1:] == ["capture"]:
        dest = DEST / "baseline.json"
        if dest.exists():
            raise SystemExit("Baseline is already captured")
        prior = json.loads((ROOT / "tmp/step9de/reproducibility_manifest.json").read_text(encoding="utf-8"))
        paths = {ROOT / p for p in prior["entries"]}
        paths.update(p for p in BASE.rglob("*") if p.is_file())
        paths.update(ROOT / p for p in ("docs/STEP9DE_IMPLEMENTATION_REPORT.md", "docs/STEP9DE_NOTEBOOK_EVIDENCE.ipynb",
                                          "structured_openpnm_workflow.ipynb", "structured_openpnm_2d_diagnostics.ipynb"))
        dest.write_text(json.dumps({p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}, indent=2))
    print(check())

