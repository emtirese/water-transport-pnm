"""Read every legacy D32 assertion independently; never update its baseline."""
import csv
import difflib
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/d32_integrity_investigation'
BASE=ROOT/'outputs/structured_main/manual_reference_case/micro_groove/g2d_coupled_dry_transport'


def digest(data):return hashlib.sha256(data).hexdigest()


def inspect(stage):
    folder=OUT/stage
    folder.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((BASE/'pre_implementation_SHA256.json').read_text(encoding='utf-8'))
    rows=[]
    for rel,expected in frozen.items():
        path=ROOT/rel
        raw=path.read_bytes() if path.is_file() else None
        asserted=rel!='structured_bpp_microgroove_workflow.ipynb'
        row={'path':rel,'d32_hash_asserted':asserted,'expected_sha256':expected,'actual_sha256':digest(raw) if raw is not None else '',
             'status':'MISSING' if raw is None else 'MATCH' if digest(raw)==expected else 'MISMATCH',
             'current_crlf_count':raw.count(b'\r\n') if raw is not None else 0,
             'current_lf_count':raw.count(b'\n') if raw is not None else 0}
        if raw is not None and (row['status']!='MATCH' or rel.endswith('bpp_microgroove_g2c.py')):
            gitpath=rel.replace('\\','/')
            result=subprocess.run(['git','show','HEAD:'+gitpath],cwd=ROOT,capture_output=True)
            if result.returncode==0:
                old=result.stdout
                row['git_HEAD_sha256']=digest(old)
                variants={'HEAD_bytes':old,'HEAD_as_CRLF':old.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'),
                          'HEAD_as_LF':old.replace(b'\r\n',b'\n')}
                matched=[(name,value) for name,value in variants.items() if digest(value)==expected]
                row['frozen_blob_recovered']=bool(matched)
                row['frozen_blob_variant']=matched[0][0] if matched else ''
                reference=matched[0][1] if matched else old
                row['normalized_content_equal']=raw.replace(b'\r\n',b'\n')==reference.replace(b'\r\n',b'\n')
                if path.suffix in ('.py','.json','.ipynb','.md','.txt'):
                    diff=''.join(difflib.unified_diff(reference.decode('utf-8-sig').splitlines(True),raw.decode('utf-8-sig').splitlines(True),fromfile='frozen/'+gitpath,tofile='working/'+gitpath))
                    (folder/(gitpath.replace('/','__')+'.diff')).write_text(diff,encoding='utf-8')
                if rel.endswith('diagnostics\\bpp_microgroove_g2c.py'):
                    (folder/'g2c_working_source.py').write_bytes(raw)
                    if matched:(folder/'g2c_frozen_source.py').write_bytes(reference)
        rows.append(row)
    old=json.loads((BASE/'original_notebook_snapshot.json').read_text(encoding='utf-8'))
    notebook=json.loads((ROOT/'structured_bpp_microgroove_workflow.ipynb').read_text(encoding='utf-8'))
    code='\n'.join(''.join(c['source']) for c in notebook['cells'][len(old['cells']):] if c['cell_type']=='code')
    notebook_checks={'original_cells_identical':notebook['cells'][:len(old['cells'])]==old['cells'],
                     'metadata_identical':notebook['metadata']==old['metadata'],
                     'disabled_flag_present':'RUN_G2D_COUPLED_DRY = False' in code,
                     'guard_present':'if RUN_G2D_COUPLED_DRY:' in code}
    summary={'stage':stage,'baseline_sha256':digest((BASE/'pre_implementation_SHA256.json').read_bytes()),
             'total_entries':len(rows),'hash_asserted_entries':sum(r['d32_hash_asserted'] for r in rows),
             'asserted_mismatches':[r for r in rows if r['d32_hash_asserted'] and r['status']!='MATCH'],
             'notebook_structural_checks':notebook_checks,'files':rows}
    (folder/'protected_file_comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (folder/'protected_file_comparison.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in summary.items() if k!='files'},indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage');stage=p.parse_args().stage
    if stage in ('capture-preservation','check-preservation'):
        paths=[]
        for root in (ROOT/'configs',ROOT/'outputs/structured_main/manual_reference_case'):
            paths.extend(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        snapshot={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in paths}
        target=OUT/'saved_outputs_and_configs_before_tests.json'
        if stage=='capture-preservation':
            if target.exists():raise FileExistsError(target)
            target.write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
            print('Preservation hashes recorded:',len(snapshot))
        else:
            before=json.loads(target.read_text())
            changes={k:{'before':v,'after':snapshot.get(k)} for k,v in before.items() if snapshot.get(k)!=v}
            added=sorted(set(snapshot)-set(before))
            report={'checked_files':len(before),'changes':changes,'added_files':added,'unchanged':not changes and not added}
            (OUT/'saved_outputs_and_configs_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(json.dumps(report,indent=2))
    else:inspect(stage)
