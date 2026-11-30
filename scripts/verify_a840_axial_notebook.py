"""Execute the dedicated notebook in three clean pnm_env kernels."""
from pathlib import Path
import json
import subprocess
import sys
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'outputs/structured_main/manual_reference_case/micro_groove/g2d_a840_axial_bc_study'
SOURCE=ROOT/'structured_a840_axial_bc_study.ipynb'


def worker(mode):
    notebook=nbformat.read(SOURCE,as_version=4)
    cells=[c for c in notebook.cells if 'parameters' in c.metadata.get('tags',[])]
    if len(cells)!=1:raise ValueError('Expected one configuration cell')
    cells[0].source=cells[0].source.replace('AXIAL_BC_MODE = "compare"',f'AXIAL_BC_MODE = "{mode}"')
    nbformat.validate(notebook)
    client=NotebookClient(notebook,timeout=600,kernel_name='pnm_env',resources={'metadata':{'path':str(ROOT)}})
    client.execute()
    nbformat.write(notebook,STUDY/'logs'/f'notebook_{mode}_executed.ipynb')


def main():
    logs=STUDY/'logs';logs.mkdir(exist_ok=True)
    results=[]
    for mode in ('compare','no_flux','periodic'):
        run=subprocess.run([sys.executable,__file__,'--worker',mode],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (logs/f'notebook_{mode}_kernel_log.txt').write_text(run.stdout+run.stderr,encoding='utf-8')
        if run.returncode:
            (logs/'notebook_modes_verification.json').write_text(json.dumps({'status':'BLOCKED','failed_mode':mode,'returncode':run.returncode,'kernel':'pnm_env','error':run.stdout+run.stderr,'completed_modes':results},indent=2),encoding='utf-8')
            raise RuntimeError(f'Clean Jupyter kernel execution failed for {mode}; see notebook_{mode}_kernel_log.txt')
        directory=STUDY if mode=='compare' else STUDY/'mode_checks'/mode
        manifest=json.loads((directory/'manifest.json').read_text())
        if manifest['status']!='PASS' or manifest['identity']['mode']!=mode:raise AssertionError('Mode/status mismatch')
        results.append({'mode':mode,'status':'PASS','clean_kernel':'pnm_env','output_directory':str(directory)})
        print(mode,'PASS',flush=True)
    (logs/'notebook_modes_verification.json').write_text(json.dumps({'status':'PASS','modes':results},indent=2),encoding='utf-8')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2])
    else:main()
