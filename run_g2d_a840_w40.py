"""Independent W40 runner; plot_only never executes a simulation."""
import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('run_and_plot','plot_only'),default='run_and_plot')
    p.add_argument('--axial-bc-mode',choices=('periodic',),default='periodic')
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    if args.mode=='run_and_plot':
        from openpnm_project.diagnostics.bpp_microgroove_w40 import run_study
        kwargs={'axial_bc_mode':args.axial_bc_mode}
        if args.output_dir is not None:kwargs['output']=args.output_dir
        output=run_study(**kwargs)
    else:
        output=args.output_dir
    from openpnm_project.plotting.bpp_microgroove_w40_poster import build_package
    print(build_package(output),flush=True)


if __name__=='__main__':main()
