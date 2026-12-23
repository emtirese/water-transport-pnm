"""Regenerate plots and capture actual display outputs under a no-solve guard."""
import base64
from contextlib import ExitStack
import hashlib
import sys
from unittest.mock import patch

from step12c_pre_baseline import ROOT, DEST, check, write
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import openpnm as op
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from PIL import Image

from openpnm_project.plotting.reduced_step12c_pre import display_comparison, plot_comparison, FIGURES
from openpnm_project.diagnostics.reduced_step12c_pre import OUTPUT


def main():
    before = set(op.Workspace())
    show = ("from openpnm_project.plotting.reduced_step12c_pre import display_comparison\n"
            "display_comparison(enabled=True)\n")
    shell = InteractiveShell.instance()
    shell.enable_gui = lambda *a:None
    with ExitStack() as stack:
        spies = {name:stack.enter_context(patch.object(getattr(op.algorithms,name),"run",side_effect=AssertionError))
                 for name in ("FickianDiffusion","FourierConduction","InvasionPercolation")}
        paths = plot_comparison()
        assert tuple(p.name for p in paths)==FIGURES
        with capture_output(display=True) as captured:
            result = shell.run_cell(show,store_history=False)
        if result.error_in_exec:
            raise result.error_in_exec
        outputs = [{"output_type":"display_data","data":o.data,"metadata":o.metadata} for o in captured.outputs]
        assert [base64.b64decode(o["data"]["image/png"]) for o in outputs if "image/png" in o["data"]]==[
            p.read_bytes() for p in paths]
        assert sum("text/markdown" in o["data"] for o in outputs)==2
        assert not any(spy.call_count for spy in spies.values())
    assert before==set(op.Workspace())
    figures = []
    for path in paths:
        with Image.open(path) as im:
            preview = DEST/("review_"+path.name)
            im.resize((1000,round(im.height*1000/im.width))).save(preview)
        figures.append({"path":path.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    cells = [{"cell_type":"markdown","metadata":{},"source":["# Step 12c-pre · Controlled vapor-accessibility comparison\n",
        "Prescribed snapshots and archived forecasts. This notebook displays the isolated experiment.\n"]},
        {"cell_type":"code","metadata":{},"execution_count":1,"source":show.splitlines(True),"outputs":outputs}]
    write(ROOT/"docs/STEP12C_PRE_NOTEBOOK_EVIDENCE.ipynb",dict(nbformat=4,nbformat_minor=4,metadata={},cells=cells))
    write(DEST/"output_verification.json",{"inline_pngs":3,"inline_tables":2,"figures":figures,
          "solver_calls":{n:s.call_count for n,s in spies.items()},"workspace_preserved":True,"protection":check()})
    print("Verified three PNGs and two live IPython table outputs")


if __name__=="__main__":
    main()

