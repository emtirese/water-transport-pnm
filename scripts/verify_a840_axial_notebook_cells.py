"""Fallback cell validation in fresh IPython processes, NOT a ZMQ kernel test."""
from pathlib import Path
import json
import subprocess
import sys
import nbformat

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'outputs/structured_main/manual_reference_case/micro_groove/g2d_a840_axial_bc_study'


def worker(mode):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    shell=InteractiveShell.instance()
    notebook=nbformat.read(ROOT/'structured_a840_axial_bc_study.ipynb',as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if 'parameters' in cell.metadata.get('tags',[]):
            cell.source=cell.source.replace('AXIAL_BC_MODE = "compare"',f'AXIAL_BC_MODE = "{mode}"')
    counter=0
    for cell in notebook.cells:
        if cell.cell_type!='code':continue
        counter+=1
        with capture_output(display=True) as captured:
            execution=shell.run_cell(cell.source,store_history=False)
        execution.raise_error()
        cell.execution_count=counter;cell.outputs=[]
        if captured.stdout:cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
        if captured.stderr:cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    notebook.metadata['execution_validation']={'engine':'fresh IPython process; not Jupyter/ZMQ','mode':mode}
    nbformat.write(notebook,STUDY/'logs'/f'notebook_{mode}_IPython_cells_executed.ipynb')
    print(mode,'cell execution PASS',flush=True)


def main():
    results=[]
    for mode in ('compare','no_flux','periodic'):
        run=subprocess.run([sys.executable,__file__,'--worker',mode],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (STUDY/'logs'/f'notebook_{mode}_IPython_cells_log.txt').write_text(run.stdout+run.stderr,encoding='utf-8')
        print(run.stdout,flush=True)
        if run.returncode:raise RuntimeError(f'Notebook cell execution failed: {mode}; see saved log')
        results.append({'mode':mode,'status':'PASS','engine':'fresh IPython process, not Jupyter/ZMQ'})
    (STUDY/'logs/notebook_cell_execution_verification.json').write_text(json.dumps({'status':'PASS','modes':results,'Jupyter_kernel_validation':'BLOCKED: pnm_env ZeroMQ local TCP bind aborts before cells'},indent=2),encoding='utf-8')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2])
    else:main()
