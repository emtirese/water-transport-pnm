"""Regenerate Figure 17 and notebook evidence from saved results only."""
import base64
from contextlib import ExitStack
import copy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

from step12ab_baseline import ROOT, BASE, DEST, NOTEBOOKS, check, read, write

sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use("Agg")
import openpnm as op
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from PIL import Image

from openpnm_project.diagnostics import reduced_step12ab as diag
from openpnm_project.plotting.reduced_step12ab import display_first_event, plot_first_event, FILES

SWITCH = "RUN_STEP12AB_FIRST_EVENT_DIAGNOSTIC"


def notebook_sections():
    for name in NOTEBOOKS:
        path = ROOT/name
        prior = read(DEST/("before_"+name))
        edited = copy.deepcopy(prior)
        md, code = [c for c in edited["cells"] if c.get("metadata",{}).get("step9bc")]
        md["source"] += ("\n## Step 12a/b · First synchronized liquid accumulation\n\n"
            "This section displays the saved first interval and separate fixed-temperature refresh. "
            "To calculate the reference artifacts explicitly from the repository root, run "
            "the Step 12 reference verification driver in the project environment. "
            "Displaying the artifacts only validates and reads the saved results.\n").splitlines(True)
        is_two = "2d_" in name
        targets = "[reference_dir]" if is_two else "[Path(b['output_dir']) for b in main_bundles]"
        figure = "state_dir" if is_two else "state_dir / 'physics'"
        code["source"] += (f"\n{SWITCH} = False\n"
                           f"if {SWITCH}:\n"
                           "    from openpnm_project.plotting.reduced_step12ab import display_first_event\n"
                           f"    for state_dir in {targets}:\n"
                           f"        step12ab_saved = display_first_event(state_dir, {figure})\n").splitlines(True)
        compile("".join(code["source"]),name,"exec")
        for a,b in zip(prior["cells"],edited["cells"]):
            if a.get("metadata",{}).get("step9bc"):
                assert b["source"][:len(a["source"])]==a["source"]
                assert all(a[k]==b[k] for k in a if k!="source")
            else:
                assert a==b
        current = read(path)
        assert current==prior or current==edited
        if current==prior:
            write(path,edited)


def main():
    cells, path_audit = [], {}
    projects = set(op.Workspace())
    shell = InteractiveShell.instance()
    shell.enable_gui = lambda *a:None
    with ExitStack() as stack:
        spies = {n:stack.enter_context(patch.object(getattr(op.algorithms,n),"run",
                side_effect=AssertionError(f"Unexpected {n}"))) for n in
                ("FourierConduction","FickianDiffusion","InvasionPercolation")}
        advance = stack.enter_context(patch.object(diag,"advance_initial_liquid_once",side_effect=AssertionError))
        for dim, case, figures in (
                ("3d",BASE,BASE/"physics"),
                ("2d",BASE/"diagnostics_2d/reference",BASE/"diagnostics_2d/reference")):
            saved = diag.load_first_reference_event(case)
            paths = plot_first_event(saved,figures)
            assert [p.name for p in paths]==list(FILES)
            show_code = ("from pathlib import Path\n"
                         "from openpnm_project.plotting.reduced_step12ab import display_first_event\n"
                         f"display_first_event(Path({str(case)!r}), Path({str(figures)!r}))")
            with capture_output(display=True) as captured:
                run = shell.run_cell(show_code,store_history=False)
            if run.error_in_exec:
                raise run.error_in_exec
            outputs = [{"output_type":"display_data","data":o.data,"metadata":o.metadata} for o in captured.outputs]
            # IPython may also echo the returned dictionary. Evidence embeds
            # only the actual table and PNG outputs from the display helper.
            outputs = [o for o in outputs if "text/markdown" in o["data"] or "image/png" in o["data"]]
            assert sum("text/markdown" in o["data"] for o in outputs)==1
            embedded = [base64.b64decode(o["data"]["image/png"]) for o in outputs if "image/png" in o["data"]]
            assert embedded==[p.read_bytes() for p in paths]
            cells.extend([{"cell_type":"markdown","metadata":{},"source":[f"## {dim.upper()} archived first event\n"]},
                          {"cell_type":"code","metadata":{},"execution_count":len(cells)//2+1,
                           "source":show_code.splitlines(True),"outputs":outputs}])
            for i,path in enumerate(paths):
                with Image.open(path) as image:
                    image.resize((1000,round(image.height*1000/image.width))).save(DEST/f"review_{dim}_{i+1}.png")
            path_audit[dim] = [{"path":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    assert set(op.Workspace())==projects and advance.call_count==0 and not any(s.call_count for s in spies.values())
    notebook_sections()
    write(ROOT/"docs/STEP12AB_NOTEBOOK_EVIDENCE.ipynb",dict(nbformat=4,nbformat_minor=4,metadata={},cells=cells))
    write(DEST/"output_verification.json",{"inline_pngs":8,"inline_tables":2,"figure_hashes":path_audit,
          "solver_calls":{n:s.call_count for n,s in spies.items()},"advancements":advance.call_count,
          "source_prefixes_and_old_outputs_preserved":True,"protection":check()})
    print("Both saved references reloaded, eight inline Figure 17 images and two tables verified")


if __name__=="__main__":
    main()

