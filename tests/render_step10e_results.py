"""Render and preview saved Step 10e figures with no transport solves."""
import argparse
import base64
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import openpnm as op
from PIL import Image,ImageOps

from step12c_baseline import ROOT,REFERENCES,read,sha
from step10e_entry import DEST,reference_parent
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10e import FOLDER,write_json
from openpnm_project.plotting.reduced_step10e import FILENAMES,figures


def select_saved(history,parent):
    events=history["events"]
    indices=sorted(set([min(4,len(events)-1),(len(events)-1)//2,len(events)-1])) if events else []
    selected=[parent]
    source=[]
    for i in indices:
        row=events[i]
        path=Path(row["checkpoint"])
        payload=read(path)
        child=d._unpack(payload["checkpoint"])
        assert sha(path)==row["sha256"] and d._digest(child)==payload["sha256"]
        selected.append(child)
        source.append({"sequence":row["sequence"],"checkpoint":str(path),"sha256":row["sha256"]})
    return selected,source


def render(dim):
    root=REFERENCES[dim]
    case_dir=root/FOLDER
    output=root/"physics" if dim=="3d" else root
    history=read(case_dir/"history.json")
    with d.reference_session(root) as (inputs,initial):
        archived,parent=reference_parent(root,inputs,initial)
        selected,sources=select_saved(history,parent)
        array=case_dir/"figure21_dataset.npz"
        paths=figures(inputs["network"],selected,history,output,array,dim)
    manifest={"parent":{"checkpoint":str(archived),"sha256":sha(archived)},
              "selected":sources,"orientation":"y across channel and rib; z through-plane",
              "bin_convention":"Pore center and throat-midpoint weights; sum physical volumes / sum actual capacity",
              "history":str(case_dir/"history.json"),"files":{p.relative_to(ROOT).as_posix():sha(p) for p in [array,*paths]}}
    write_json(DEST/f"{dim}_figures.json",manifest)
    preview=Image.new("RGB",(1300,1230),"#eef2f6")
    for idx,path in enumerate(paths):
        with Image.open(path) as png:
            assert png.format=="PNG"
            img=ImageOps.contain(png,(632,390))
            preview.paste(img,(9+650*(idx%2)+(632-img.width)//2,10+410*(idx//2)+(390-img.height)//2))
    preview.save(DEST/f"{dim}_figure21_preview.png")
    print(dim,"saved",len(paths),"Figure 21 panels",flush=True)


def notebook():
    note=ROOT/"docs/STEP10E_REFERENCE_EVIDENCE.ipynb"
    intro=("# Step 10e — Global reference evolution\n\n"
           "Uses the committed 3D and 2D histories and Figure 21. Execution reloads files only. "
           "The changed-humidity verification lives in a separate controlled folder.")
    code=["from pathlib import Path","import json","from IPython.display import display, Image, Markdown",
          "root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'openpnm_project').is_dir())",
          "for dim in ('3d', '2d'):","    evidence = json.loads((root / 'tmp/step10e' / f'{dim}_summary.json').read_text(encoding='utf-8'))",
          "    display(Markdown(f\"## {dim.upper()} — {evidence['classification']}\\n\\n"
          "{evidence['accepted_count']} events · {evidence['stop']}\"))",
          "    manifest = json.loads((root / 'tmp/step10e' / f'{dim}_figures.json').read_text(encoding='utf-8'))",
          "    for filename in manifest['files']:","        if filename.endswith('.png'):",
          "            display(Image(filename=str(root / filename), width=850))"]
    cells=[{"cell_type":"markdown","id":"step10e-overview","metadata":{},"source":intro.splitlines(keepends=True)},
           {"cell_type":"code","id":"step10e-display","metadata":{},"source":[line+"\n" for line in code],
            "execution_count":None,"outputs":[]}]
    for dim in ("3d","2d"):
        status=read(DEST/f"{dim}_summary.json")
        image=base64.b64encode((DEST/f"{dim}_figure21_preview.png").read_bytes()).decode()
        cells.append({"cell_type":"markdown","id":f"{dim}-summary","metadata":{},
                      "source":[f"### Verified {dim.upper()} result\n\n"
                                f"{status['accepted_count']} accepted events. {status['classification']}."]})
        cells.append({"cell_type":"code","id":f"{dim}-verified-preview","metadata":{},"source":[],
                      "execution_count":None,"outputs":[{"output_type":"display_data",
                         "data":{"image/png":image},"metadata":{"image/png":{"width":1040}}}]})
    note.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python",
                              "name":"python3"}},"nbformat":4,"nbformat_minor":5},indent=1)+"\n",encoding="utf-8")
    print("Saved notebook evidence",note,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--case",choices=("2d","3d","both"),default="both")
    args=cli.parse_args()
    with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        for case in REFERENCES if args.case=="both" else (args.case,):
            render(case)
    if args.case=="both":
        notebook()

