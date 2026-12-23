"""Render the final figures from validated local checkpoints."""
import sys
from unittest.mock import patch

from step12c_baseline import DEST, REFERENCES, ROOT, sha, write
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import openpnm as op
from PIL import Image

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.plotting.reduced_step12c import plot_growth_event


def main():
    figures = {}
    for dim,folder in REFERENCES.items():
        path = (folder/"physics"/"18_Level_A_Synchronized_Growth.png" if dim=="3d" else
                folder/"18_Level_A_Synchronized_Growth_2D.png")
        with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError), \
             patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError):
            with d.reference_session(folder) as (inputs,parent):
                child = d.load_checkpoint(folder/d.FOLDER/"event_0001.json",inputs,parent)
                plot_growth_event(inputs["network"],parent,child,path,two_dimensional=dim=="2d")
        with Image.open(path) as figure:
            assert figure.format=="PNG"
            dimensions = list(figure.size)
            figure.thumbnail((1100,500))
            figure.save(DEST/f"{dim}_figure_preview.png")
        figures[dim] = {"path":path.relative_to(ROOT).as_posix(),"sha256":sha(path),"pixels":dimensions}
    write(DEST/"figures.json",figures)


if __name__=="__main__":
    main()

