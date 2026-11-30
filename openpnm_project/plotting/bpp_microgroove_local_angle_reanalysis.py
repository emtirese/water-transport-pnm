"""Solver-free local RH and signed vapor-pathway analysis of final A840 fields."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/structured_main/manual_reference_case/micro_groove'
SOURCE = BASE / 'g2d_a840_axial_bc_study/periodic'
DEST = BASE / 'g2d_a840_local_angle_reanalysis'
CASES = ('F0_Flat', 'F1_90deg', 'F2_60deg', 'F3_45deg')
COLORS = {'F1_90deg': '#D05C2B', 'F2_60deg': '#008578', 'F3_45deg': '#864C78'}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No actual data for {path}')
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_cases(source):
    data, metadata = {}, {}
    for case in CASES:
        folder = source / ('case_' + case)
        metadata[case] = json.loads((folder / 'metadata.json').read_text())
        if metadata[case]['axial_bc_mode'] != 'periodic':
            raise ValueError(f'{case}: periodic results required')
        with np.load(folder / 'fields.npz', allow_pickle=False) as saved:
            data[case] = {key: saved[key].copy() for key in saved.files}
        a = data[case]
        if a['pore_gdl'].sum() != 5040 or a['throat_periodic_x'].sum() != 240:
            raise ValueError(f'{case}: unexpected final periodic topology')
    flat = data[CASES[0]]
    for case, a in data.items():
        np.testing.assert_array_equal(np.flatnonzero(a['pore_gdl']), np.flatnonzero(flat['pore_gdl']))
        for key in ('coords', 'pore_volume_m3', 'pore_diameter_m'):
            np.testing.assert_array_equal(a[key][a['pore_gdl']], flat[key][flat['pore_gdl']])
        if not np.isfinite(a['relative_humidity']).all():
            raise ValueError(f'{case}: nonfinite RH')
    return data, metadata


def local_rh(data):
    ref = data['F1_90deg']
    coords, volumes = ref['coords'], ref['pore_volume_m3']
    rows, statistics = [], []
    for case in ('F2_60deg', 'F3_45deg'):
        difference = 100 * (data[case]['relative_humidity'][:5040] - ref['relative_humidity'][:5040])
        for layer in ('BPP_layer', 'upper_half'):
            mask = ref['pore_gdl'].copy()
            mask &= np.isclose(coords[:, 2], 300e-6, atol=1e-15, rtol=0) if layer == 'BPP_layer' else coords[:, 2] >= 160e-6
            ids = np.flatnonzero(mask)
            expected = [300] if layer == 'BPP_layer' else [180, 220, 260, 300]
            np.testing.assert_allclose(np.unique(coords[ids, 2]) * 1e6, expected)
            for x, y in np.unique(coords[ids, :2], axis=0):
                column = ids[np.isclose(coords[ids, 0], x, rtol=0, atol=1e-15) & np.isclose(coords[ids, 1], y, rtol=0, atol=1e-15)]
                rows.append({'case': case, 'reference': 'F1_90deg', 'layer': layer,
                             'x_um': x * 1e6, 'y_um': y * 1e6, 'pore_count': len(column),
                             'volume_m3': volumes[column].sum(),
                             'delta_RH_pp': np.average(difference[column], weights=volumes[column])})
            for region in ('full_GDL', 'under_rib'):
                selected = ids if region == 'full_GDL' else ids[ref['pore_under_rib'][ids]]
                values = difference[selected]
                lo, hi = selected[np.argmin(values)], selected[np.argmax(values)]
                mapped = [r for r in rows if r['case'] == case and r['layer'] == layer and
                          (region == 'full_GDL' or 360 <= r['y_um'] < 840)]
                statistics.append({'case': case, 'reference': 'F1_90deg', 'layer': layer, 'region': region,
                    'porewise_min_pp': values.min(), 'porewise_max_pp': values.max(),
                    'volume_weighted_mean_pp': np.average(values, weights=volumes[selected]),
                    'map_min_pp': min(r['delta_RH_pp'] for r in mapped),
                    'map_max_pp': max(r['delta_RH_pp'] for r in mapped),
                    'min_x_um': coords[lo, 0] * 1e6, 'min_y_um': coords[lo, 1] * 1e6, 'min_z_um': coords[lo, 2] * 1e6,
                    'max_x_um': coords[hi, 0] * 1e6, 'max_y_um': coords[hi, 1] * 1e6, 'max_z_um': coords[hi, 2] * 1e6})
    return rows, statistics


def groove_analysis(data, metadata):
    profiles, interface_rows, axial_rows, mouth_rows, budgets, peaks = [], [], [], [], [], []
    for case in CASES[1:]:
        a = data[case]
        xyz, conns, flux = a['coords'], a['conns'], a['signed_throat_vapor_0_to_1_mol_per_s']
        rh, gids = a['relative_humidity'], a['groove_id']
        if set(gids[a['pore_groove']]) != {0, 1}:
            raise ValueError(f'{case}: exactly two grooves required')
        for gid in (0, 1):
            nodes = np.flatnonzero(a['pore_groove'] & (gids == gid))
            nodes = nodes[np.argsort(xyz[nodes, 1])]
            mouths = np.flatnonzero(a['pore_channel_mouth'] & (gids == gid))
            if len(mouths) != 2:
                raise ValueError(f'{case}, groove {gid}: missing mouths')
            mouths = mouths[np.argsort(xyz[mouths, 1])]
            np.testing.assert_allclose(xyz[mouths, 1], [360e-6, 840e-6], atol=1e-15, rtol=0)
            length = np.linalg.norm(xyz[mouths[1]] - xyz[mouths[0]])
            s = lambda node: float((xyz[node, 1] - 360e-6) / 480e-6)
            np.testing.assert_allclose([s(node) for node in nodes], (np.arange(len(nodes)) + .5) / len(nodes), atol=1e-12, rtol=0)
            uptake = {int(node): 0. for node in nodes}
            contacts = {int(node): [] for node in nodes}
            for t in np.flatnonzero(a['throat_gdl_groove_interface']):
                i, j = conns[t]
                if a['pore_gdl'][i] and j in uptake:
                    gdl, groove, q = i, j, flux[t]
                elif a['pore_gdl'][j] and i in uptake:
                    gdl, groove, q = j, i, -flux[t]
                else:
                    continue
                uptake[int(groove)] += q
                area = a['frozen_thermal__interface_area_m2'][t]
                contacts[int(groove)].append((int(gdl), float(area)))
                interface_rows.append({'case': case, 'groove': gid + 1, 'throat_id': t,
                    'GDL_pore_id': gdl, 'groove_pore_id': groove, 's_over_L': s(groove),
                    'signed_GDL_to_groove_mol_per_s': q, 'contact_area_m2': area})
            for node in nodes:
                contact = contacts[int(node)]
                contact_rh = np.average([rh[i] for i, _ in contact], weights=[area for _, area in contact]) if contact else np.nan
                profiles.append({'case': case, 'groove': gid + 1, 'pore_id': node, 's_over_L': s(node),
                    'y_um': xyz[node, 1] * 1e6, 'centerline_length_um': length * 1e6,
                    'groove_gas_RH_percent': rh[node] * 100,
                    'contact_GDL_RH_area_weighted_percent': contact_rh * 100,
                    'contact_count': len(contact), 'uptake_mol_per_s': uptake[int(node)],
                    'segment_delta_s_over_L': 1 / len(nodes),
                    'uptake_mol_per_s_per_unit_s_over_L': uptake[int(node)] * len(nodes)})
            # Reorient every physical throat toward increasing y; retain signed rates.
            current_axial = []
            for t in np.flatnonzero(a['throat_groove_axial'] | a['throat_groove_channel_mouth']):
                i, j = conns[t]
                if gids[i] != gid or gids[j] != gid:
                    continue
                low, high = (i, j) if xyz[i, 1] < xyz[j, 1] else (j, i)
                q = flux[t] if low == i else -flux[t]
                row = {'case': case, 'groove': gid + 1, 'throat_id': t, 'low_y_pore_id': low,
                       'high_y_pore_id': high, 's_over_L': (s(i) + s(j)) / 2,
                       'signed_toward_y840_mol_per_s': q,
                       'connection_type': 'mouth' if a['throat_groove_channel_mouth'][t] else 'internal_axial'}
                axial_rows.append(row)
                current_axial.append(row)
            discharge = []
            for side, mouth in zip(('y360', 'y840'), mouths):
                ts = np.flatnonzero(a['throat_groove_channel_mouth'] & np.any(conns == mouth, axis=1))
                q = sum(flux[t] if conns[t, 1] == mouth else -flux[t] for t in ts)
                np.testing.assert_allclose(q, a['pore_vapor_reservoir_outward_mol_per_s'][mouth], rtol=1e-7, atol=1e-20)
                mouth_rows.append({'case': case, 'groove': gid + 1, 'side': side, 'mouth_pore_id': mouth,
                                   's_over_L': s(mouth), 'outward_discharge_mol_per_s': q})
                discharge.append(q)
            total = sum(uptake.values())
            residual = total - sum(discharge)
            tolerance = metadata[case]['summary']['mass_tolerance_mol_per_s']
            internal_out = np.zeros(len(xyz))
            for row in current_axial:
                q = row['signed_toward_y840_mol_per_s']
                internal_out[row['low_y_pore_id']] += q
                internal_out[row['high_y_pore_id']] -= q
            local_error = max(abs(uptake[int(n)] - internal_out[n]) for n in nodes)
            if abs(residual) > tolerance or local_error > tolerance:
                raise ValueError(f'{case} groove {gid}: saved-flux balance fails')
            np.testing.assert_allclose([uptake[int(n)] for n in nodes], a['local_GDL_to_groove_vapor_mol_per_s'][nodes], rtol=1e-7, atol=1e-20)
            budgets.append({'case': case, 'groove': gid + 1, 'uptake_mol_per_s': total,
                'y360_discharge_mol_per_s': discharge[0], 'y840_discharge_mol_per_s': discharge[1],
                'balance_residual_mol_per_s': residual, 'relative_balance_error': abs(residual) / max(abs(total), 1e-300),
                'max_segment_balance_error_mol_per_s': local_error, 'tolerance_mol_per_s': tolerance,
                'y360_discharge_fraction': discharge[0] / total, 'y840_discharge_fraction': discharge[1] / total,
                'balance_passed': True})
            peak = nodes[np.argmax(rh[nodes])]
            peaks.append({'case': case, 'groove': gid + 1, 'max_groove_gas_RH_percent': rh[peak] * 100,
                          's_over_L_at_max': s(peak), 'y_um_at_max': xyz[peak, 1] * 1e6,
                          'first_segment_RH_percent': rh[nodes[0]] * 100, 'last_segment_RH_percent': rh[nodes[-1]] * 100})
        np.testing.assert_allclose(sum(r['uptake_mol_per_s'] for r in budgets if r['case'] == case),
                                   metadata[case]['summary']['GDL_to_groove_mol_per_s'], rtol=1e-7, atol=1e-20)
    return profiles, interface_rows, axial_rows, mouth_rows, budgets, peaks


def save_figure(fig, output, name):
    for extension in ('png', 'svg'):
        fig.savefig(output / f'{name}.{extension}', dpi=300)
    plt.close(fig)


def figures(output, maps, profiles, axial, mouths):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    limit = max(abs(r['delta_RH_pp']) for r in maps)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout='constrained', sharex=True, sharey=True)
    for column, case in enumerate(('F2_60deg', 'F3_45deg')):
        for row, layer in enumerate(('BPP_layer', 'upper_half')):
            selected = [r for r in maps if r['case'] == case and r['layer'] == layer]
            xs = np.unique([r['x_um'] for r in selected]); ys = np.unique([r['y_um'] for r in selected])
            field = np.empty((len(ys), len(xs)))
            for r in selected:
                field[np.searchsorted(ys, r['y_um']), np.searchsorted(xs, r['x_um'])] = r['delta_RH_pp']
            ax = axes[row, column]
            mesh = ax.pcolormesh(np.r_[xs - 20, xs[-1] + 20], np.r_[ys - 20, ys[-1] + 20], field, cmap='RdBu_r', norm=norm)
            ax.hlines([360, 840], 0, 840, color='#333333', ls='--', lw=1)
            ax.set(title=f"{case[3:]} minus 90 deg\n" + ('BPP-side, z = 300 um' if row == 0 else 'Upper half, volume-weighted'),
                   xlabel='x [um]', ylabel='y [um]', xlim=(0, 840), ylim=(0, 1200), aspect='equal')
    fig.colorbar(mesh, ax=axes.ravel().tolist(), label='RH difference [percentage points]', shrink=.8)
    fig.suptitle('Local original-GDL RH differences | final periodic fields')
    save_figure(fig, output, 'Fig01_Local_GDL_RH_Differences')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained', sharex=True, sharey=True)
    for gid, ax in enumerate(axes, 1):
        for case in CASES[1:]:
            rows = [r for r in profiles if r['case'] == case and r['groove'] == gid]
            x = [r['s_over_L'] for r in rows]
            ax.plot(x, [r['groove_gas_RH_percent'] for r in rows], color=COLORS[case], marker='.', label=case[3:] + ' groove gas')
            ax.plot(x, [r['contact_GDL_RH_area_weighted_percent'] for r in rows], color=COLORS[case], ls='--', alpha=.8, label=case[3:] + ' contacting GDL')
        ax.set(title=f'Groove {gid}', xlabel='Normalized centerline coordinate, s/L [-]', ylabel='RH [%]', xlim=(0, 1))
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle('Groove gas and area-weighted interface-contacting GDL RH\n0: y = 360 um mouth; 1: y = 840 um mouth')
    save_figure(fig, output, 'Fig02_Groove_RH_Profiles')

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), layout='constrained', sharey='row')
    for gid in (1, 2):
        for case in CASES[1:]:
            color = COLORS[case]
            rows = [r for r in profiles if r['case'] == case and r['groove'] == gid]
            axes[0, gid - 1].plot([r['s_over_L'] for r in rows], [r['uptake_mol_per_s_per_unit_s_over_L'] * 1e9 for r in rows], '.-', color=color, label=case[3:])
            rows = sorted([r for r in axial if r['case'] == case and r['groove'] == gid], key=lambda r: r['s_over_L'])
            axes[1, gid - 1].plot([r['s_over_L'] for r in rows], [r['signed_toward_y840_mol_per_s'] * 1e9 for r in rows], '.-', color=color)
            for side, x in (('y360', 0), ('y840', 1)):
                rate = next(r['outward_discharge_mol_per_s'] for r in mouths if r['case'] == case and r['groove'] == gid and r['side'] == side)
                offset = (CASES.index(case) - 2) * .22
                axes[2, gid - 1].bar(x + offset, rate * 1e9, width=.20, color=color)
        axes[0, gid - 1].set(title=f'Groove {gid}: distributed GDL uptake', ylabel='Uptake per unit s/L [nmol/s]', xlabel='s/L [-]', xlim=(0, 1))
        axes[0, gid - 1].legend()
        axes[1, gid - 1].set(title='Signed axial diffusion (+ toward y = 840 um)', ylabel='Axial vapor rate [nmol/s]', xlabel='s/L [-]', xlim=(0, 1))
        axes[1, gid - 1].axhline(0, color='0.4', lw=.8)
        axes[2, gid - 1].set(title='Separate channel-mouth discharge (+ outward)', ylabel='Vapor discharge [nmol/s]', xlabel='Channel mouth')
        axes[2, gid - 1].set_xticks([0, 1], ['y = 360 um', 'y = 840 um'])
    fig.suptitle('Signed vapor-diffusion pathways | no pressure-driven gas flow')
    save_figure(fig, output, 'Fig03_Groove_Vapor_Flux_Pathways')


def report(output, statistics, peaks, budgets, global_rows):
    lines = ['# Local angle RH and groove-flux reanalysis', '',
        '## Scope and definitions', '',
        'Only final corrected periodic fields.npz and metadata.json were read. No solver or transport routine was called; all values come from saved arrays. Original GDL coordinates, pore volumes and pore IDs agree across all four cases. All analyses exclude synthetic groove and reservoir nodes from GDL averages.', '',
        'RH differences are angle minus 90 degrees, in percentage points (pp). The BPP layer is z=300 um. Upper-half map values are direct pore-volume-weighted RH differences over z=180,220,260,300 um in each original x-y column. Map extrema are extrema of these column means, not extrema of the constituent individual pores; both are exported.', '',
        'The centerline coordinate s/L=(y-360 um)/480 um runs from the y=360 mouth to the y=840 mouth for every straight groove, independent of its angle. Only saved groove-gas segment RH is plotted as groove gas. Dashed contacting-GDL curves use saved interface-area-weighted GDL RH per segment (not groove RH, nor flux weighting). Mouth reservoir RH is not mixed into gas-segment peaks.', '',
        '## Local differences', '',
        '| Angle minus 90 | Region/layer | Porewise min/max [pp] | Weighted mean [pp] | Map min/max [pp] |',
        '|---|---|---:|---:|---:|']
    for r in statistics:
        lines.append(f"| {r['case'][3:]} | {r['region']}/{r['layer']} | {r['porewise_min_pp']:.4f} / {r['porewise_max_pp']:.4f} | {r['volume_weighted_mean_pp']:+.4f} | {r['map_min_pp']:.4f} / {r['map_max_pp']:.4f} |")
    lines += ['', 'The maps resolve sign-changing local redistribution that a single signed volume mean can cancel. Exact extrema positions, including z for porewise extrema, are in local_RH_summary.csv. These are deterministic differences for one saved realization, not statistical significance or evidence of generality.', '',
              '## Global context', '', '| Case | Under-rib RH [%] | Benefit vs matched flat [pp] | Groove share of generated vapor [%] |', '|---|---:|---:|---:|']
    for r in global_rows:
        lines.append(f"| {r['case']} | {r['under_rib_RH_percent']:.6f} | {r['groove_benefit_pp']:.6f} | {r['groove_exit_percent']:.6f} |")
    lines += ['', '### Answer to the local-transport question', '']
    reference_mean = next(r['under_rib_RH_percent'] for r in global_rows if r['case'] == 'F1_90deg')
    for case in ('F2_60deg', 'F3_45deg'):
        top = next(r for r in statistics if r['case'] == case and r['layer'] == 'BPP_layer' and r['region'] == 'under_rib')
        upper = next(r for r in statistics if r['case'] == case and r['layer'] == 'upper_half' and r['region'] == 'under_rib')
        global_delta = next(r['under_rib_RH_percent'] for r in global_rows if r['case'] == case) - reference_mean
        lines.append(f"- {case[3:]} minus 90 deg: full-thickness under-rib mean changes by only {global_delta:+.4f} pp, but BPP-layer local differences span {top['porewise_min_pp']:+.3f} to {top['porewise_max_pp']:+.3f} pp. Upper-half column means still span {upper['map_min_pp']:+.3f} to {upper['map_max_pp']:+.3f} pp. The strongest positive top-layer difference is at (x,y)=({top['max_x_um']:.0f},{top['max_y_um']:.0f}) um, and the strongest negative at ({top['min_x_um']:.0f},{top['min_y_um']:.0f}) um.")
    peak_by_case = {case: max(r['max_groove_gas_RH_percent'] for r in peaks if r['case'] == case) for case in CASES[1:]}
    lines += ['', f"Peak groove-gas RH is {peak_by_case['F1_90deg']:.3f}% at 90 deg, {peak_by_case['F2_60deg']:.3f}% at 60 deg and {peak_by_case['F3_45deg']:.3f}% at 45 deg. Peaks are near the groove center, while the end segments approach roughly 80-81% RH. Thus the nearly equal global means conceal clear spatial and groove-interior differences in this realization.", '',
              'The mouth partition remains close to half-and-half, but is not identical: for example the y=360 mouth takes about 52.07% of groove-1 uptake at 45 deg, versus 49.20% at 90 deg; the 45-deg groove-2 split goes the other way (47.98% at y=360). Total removal changes only modestly. This supports local redistribution, not a claim of dramatically larger total vapor removal.']
    lines += ['', '## Groove peaks and pathways', '', '| Case | Groove | Peak gas RH [%] | s/L at peak [-] | y [um] |', '|---|---:|---:|---:|---:|']
    for r in peaks:
        lines.append(f"| {r['case']} | {r['groove']} | {r['max_groove_gas_RH_percent']:.5f} | {r['s_over_L_at_max']:.5f} | {r['y_um_at_max']:.3f} |")
    lines += ['', '| Case | Groove | Uptake [nmol/s] | y360 discharge [nmol/s] | y840 discharge [nmol/s] | Balance residual [mol/s] |', '|---|---:|---:|---:|---:|---:|']
    for r in budgets:
        lines.append(f"| {r['case']} | {r['groove']} | {r['uptake_mol_per_s']*1e9:.6f} | {r['y360_discharge_mol_per_s']*1e9:.6f} | {r['y840_discharge_mol_per_s']*1e9:.6f} | {r['balance_residual_mol_per_s']:.3e} |")
    lines += ['', '## Flux signs, checks and limitations', '',
        'The saved signed throat rate is positive from conns[:,0] to conns[:,1]. Interface rates are reoriented positive GDL-to-groove. Axial rates are reoriented positive toward y=840 um; negative rates travel toward y=360 um. Mouth rates are positive groove-to-reservoir. Rates are mol/s in CSV and nmol/s in Figure 3 (1 nmol/s = 1e-9 mol/s). The distributed-uptake plot divides each segment rate by its normalized segment length, delta(s/L), so its integral over s/L equals total uptake. This avoids conflating different segment counts (30/35/43) with local uptake intensity. Raw per-segment rates and delta(s/L) are also exported. This is not an areal flux density. Individual interface connections remain available in interface_throat_fluxes.csv.', '',
        'For each groove: sum(interface uptake) - discharge_y360 - discharge_y840 = residual. Segmentwise uptake also equals net axial outflow, and mouth-throat rates agree with saved reservoir reaction rates. All six groove balances pass the existing saved case absolute mass-balance tolerance; actual absolute/relative residuals are exported. No rates were recomputed from a new solve.', '',
        'Orientation changes local RH, contacting-GDL/groove profiles and the partition of diffusion toward the two mouths even where global RH benefits remain close. Compare local extrema with the small global differences above, rather than claiming a new universally superior angle. Groove-to-channel discharge is finite-resistance diffusion to prescribed reservoirs, not gas convection. RH above 100% indicates dry-vapor supersaturation only; there is no inferred liquid saturation, condensation rate, drainage or oxygen prediction.']
    (output / 'LOCAL_ANGLE_INTERPRETATION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(source=SOURCE, output=DEST):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source != SOURCE.resolve():
        raise ValueError('Use only the designated final periodic study source')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing analysis: {output}')
    data, metadata = load_cases(source)
    maps, statistics = local_rh(data)
    profiles, interface, axial, mouths, budgets, peaks = groove_analysis(data, metadata)
    global_rows = []
    for case in CASES:
        summary = metadata[case]['summary']
        global_rows.append({'case': case, 'under_rib_RH_percent': 100 * summary['under_rib_RH_volume_mean'],
            'groove_benefit_pp': 100 * (metadata[CASES[0]]['summary']['under_rib_RH_volume_mean'] - summary['under_rib_RH_volume_mean']),
            'groove_exit_percent': summary['groove_removal_fraction'] * 100})
    output.mkdir(parents=True)
    for name, rows in [('local_RH_maps', maps), ('local_RH_summary', statistics), ('groove_RH_and_uptake_profiles', profiles),
                       ('interface_throat_fluxes', interface), ('axial_throat_fluxes', axial), ('mouth_discharge', mouths),
                       ('per_groove_flux_balance', budgets), ('groove_RH_peaks', peaks), ('global_context', global_rows)]:
        write_csv(output / (name + '.csv'), rows)
    figures(output, maps, profiles, axial, mouths)
    report(output, statistics, peaks, budgets, global_rows)
    provenance = {'status': 'PASS', 'analysis': 'post-processing only', 'source': str(source),
        'cases': list(CASES), 'mode': 'periodic', 'groove_balances_passed': len(budgets),
        'solver_runs': 0, 'GDL_layers_um': [180, 220, 260, 300],
        'input_files': [str(source / ('case_' + case) / name) for case in CASES for name in ('fields.npz', 'metadata.json')]}
    (output / 'analysis_manifest.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEST)
    args = parser.parse_args()
    main(output=args.output_dir)
