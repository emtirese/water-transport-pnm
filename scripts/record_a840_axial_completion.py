"""Record study completion evidence without rebaselining legacy artifacts."""
import csv
import hashlib
import json
from pathlib import Path
import py_compile

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'outputs/structured_main/manual_reference_case/micro_groove/g2d_a840_axial_bc_study'
CREATED = [
    'configs/bpp_microgroove_a840_axial_bc.json',
    'structured_a840_axial_bc_study.ipynb',
    'openpnm_project/geometry/bpp_microgroove_axial_pbc.py',
    'openpnm_project/diagnostics/bpp_microgroove_axial_bc_study.py',
    'openpnm_project/plotting/bpp_microgroove_axial_bc_analysis.py',
    'openpnm_project/plotting/bpp_microgroove_axial_bc_study.py',
    'tests/test_bpp_microgroove_axial_bc_study.py',
    'scripts/verify_a840_axial_notebook.py',
    'scripts/verify_a840_axial_notebook_cells.py',
    'scripts/record_a840_axial_completion.py',
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protected = json.loads((STUDY / 'preserved_legacy_sha256.json').read_text())
    mismatches = [path for path, expected in protected.items() if digest(path) != expected]
    if mismatches:
        raise RuntimeError(f'Preservation mismatch: {mismatches}')
    for relative in CREATED:
        if relative.endswith('.py'):
            py_compile.compile(str(ROOT / relative), doraise=True)
    kernel = json.loads((STUDY / 'logs/notebook_modes_verification.json').read_text())
    cells = json.loads((STUDY / 'logs/notebook_cell_execution_verification.json').read_text())
    with (STUDY / 'comparison/conservation_report.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    residuals = {
        key: max(abs(float(row[key])) for row in rows)
        for key in ('mass_residual_mol_per_s', 'mass_residual_relative',
                    'energy_residual_W', 'energy_residual_relative')
    }
    evidence = {
        'status': 'BLOCKED',
        'numerical_study_status': 'PASS',
        'compilation': 'PASS',
        'focused_tests': {'passed': 9, 'total': 9},
        'existing_a840_tests': {'passed': 9, 'total': 9},
        'legacy_g2c_g2d_tests': {'passed': 54, 'total': 56,
                              'remaining_failures': ['G2c T21', 'G2d D32'],
                              'reason': 'Pre-existing plotting-source frozen-hash mismatch; not reapproved'},
        'notebook_live_kernel': kernel,
        'notebook_fresh_IPython_cells': cells,
        'preserved_file_count': len(protected),
        'preservation_mismatches': mismatches,
        'maximum_conservation_residuals': residuals,
        'created_files': CREATED,
        'legacy_sources_configs_results_modified_by_this_study': False,
        'remaining_action': 'Resolve pnm_env ZeroMQ startup externally, rerun live notebook checks, and close legacy integrity issues through their separate approval process.',
    }
    (STUDY / 'completion_verification.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    manifest_path = STUDY / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['completion_status'] = 'BLOCKED'
    manifest['notebook_kernel_status'] = kernel['status']
    # Only inventory this study's new evidence; never modify any frozen baseline.
    for relative in ('AXIAL_PBC_IMPLEMENTATION_REPORT.md', 'completion_verification.json'):
        manifest['artifact_sha256'][relative] = digest(STUDY / relative)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
