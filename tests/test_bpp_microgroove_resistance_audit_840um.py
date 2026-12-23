"""Saved-data verification of the isolated resistance audit; no transport runs."""
import json
import unittest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
from openpnm_project.diagnostics import bpp_microgroove_resistance_audit_840um as r
from openpnm_project.plotting.bpp_microgroove_g2d_realization_robustness import read


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read(r.OUTPUT/'sensitivity_cases.csv')

    def test_reference_and_solver_gates(self):
        v=json.loads((r.OUTPUT/'verification.json').read_text())
        self.assertEqual(v['status'],'PASS')
        for n in ('F0_Flat','F1_90deg'):
            self.assertEqual(v[n+'_baseline_replay']['status'],'PASS')
        self.assertEqual(v['isolated_benchmark'],'PASS')
        self.assertEqual(v['sensitivity_solver_counts']['FourierConduction.run'],0)
        self.assertEqual(v['sensitivity_solver_counts']['FickianDiffusion.run'],15)
        for key in ('InvasionPercolation.run','StokesFlow.run','Drainage.run'):
            self.assertEqual(v['sensitivity_solver_counts'][key],0)

    def test_classification_and_interface(self):
        rows=read(r.OUTPUT/'conductance_groups.csv')
        a,_=r.load('F1_90deg')
        self.assertEqual(len(rows),len(a['conns']))
        self.assertEqual(len({int(row['throat_id']) for row in rows}),len(rows))
        labels={'R1_GDL':'throat_gdl','R2_INTERFACE':'throat_gdl_groove_interface','R3_GROOVE_AXIAL':'throat_groove_axial','R4_MOUTH':'throat_groove_channel_mouth'}
        for row in rows:
            t=int(row['throat_id']);self.assertTrue(a[labels[row['group']]][t])
            self.assertGreater(float(row['vapor_conductance_mol_per_s']),0)
            self.assertAlmostEqual(float(row['signed_flux_0_to_1_mol_per_s']),a['signed_throat_vapor_0_to_1_mol_per_s'][t])
        for row in read(r.OUTPUT/'interface_area_audit.csv'):
            self.assertAlmostEqual(float(row['gas_area_m2'])/float(row['overlap_area_m2']),.5)
        # Conventional channel reservoirs stay BC nodes, not extra throat groups.
        self.assertTrue(any(row['group']=='R1_GDL' and (row['i_Dirichlet']=='True' or row['j_Dirichlet']=='True') for row in rows))

    def test_isolated_benchmark(self):
        rows=read(r.OUTPUT/'isolated_groove_benchmark.csv')
        self.assertEqual(len(rows),6)
        for row in rows:
            expected=float(row['analytical_conductance_mol_per_s'])
            self.assertAlmostEqual(float(row['assembled_conductance_mol_per_s'])/expected,1,places=9)
            if row['terminal_inclusive']=='True':
                self.assertAlmostEqual(float(row['assembled_ratio']),{90:1,60:.75,45:.5}[int(row['angle_deg'])],places=9)
            name={90:'F1_90deg',60:'F2_60deg',45:'F3_45deg'}[int(row['angle_deg'])]
            geometry=json.loads((r.SOURCE/(name+'_geometry.json')).read_text())
            ids={c['throat_id'] for c in geometry['connections'] if c['groove_id']==0 and (c['kind']=='groove_axial' or (row['terminal_inclusive']=='True' and c['kind']=='groove_channel_mouth'))}
            saved=read(r.SOURCE/(name+'_connection_geometry.csv'))
            length=sum(float(c['length_i_m'])+float(c['length_j_m']) for c in saved if int(c['throat_id']) in ids)
            self.assertAlmostEqual(length/float(row['tested_length_m']),1,places=10)

    def test_only_selected_conductance_changes_and_frozen_fields(self):
        for row in self.rows:
            group=row['group'];mult=float(row['multiplier'])
            if mult==1:
                self.assertEqual(row['reused_reference'],'True');continue
            name=group+'_g'+str(mult).replace('.','p')
            a,meta=r.load(name,r.OUTPUT);original,_=r.load('F1_90deg')
            mask=original[r.GROUPS[group].replace('.','_')]
            expected=original['vapor_conductance_mol_per_s'].copy();expected[mask]*=mult
            np.testing.assert_allclose(a['vapor_conductance_mol_per_s'],expected,rtol=r.g.TOL.regression_relative,atol=r.g.TOL.regression_absolute)
            for k in original:
                if k.startswith(('frozen_thermal','fourier_')) or k in ('pore_water_generation_mol_per_s','pore_vapor_value_BC_XB','pore_vapor_rate_BC_mol_per_s','pressure_Pa'):
                    np.testing.assert_array_equal(a[k],original[k])
            self.assertTrue(meta['thermal_owner_unchanged']);self.assertTrue(meta['BCs_unchanged'])

    def test_metrics_pairing_and_balances(self):
        mouths=read(r.OUTPUT/'individual_mouth_fluxes.csv')
        self.assertEqual(len(self.rows),16)
        for row in self.rows:
            mult=float(row['multiplier']);group=row['group']
            a,_=r.load('F1_90deg') if mult==1 else r.load(group+'_g'+str(mult).replace('.','p'),r.OUTPUT)
            flat,_=r.load('R1_GDL_flat_g'+str(mult).replace('.','p'),r.OUTPUT) if group=='R1_GDL' and mult!=1 else r.load('F0_Flat')
            m=a['pore_under_rib'];v=a['pore_volume_m3'][m];rh=a['relative_humidity'][m];fm=flat['pore_under_rib']
            mean=float(np.average(rh,weights=v));base=float(np.average(flat['relative_humidity'][fm],weights=flat['pore_volume_m3'][fm]))
            self.assertAlmostEqual(float(row['under_rib_mean_RH']),mean)
            self.assertAlmostEqual(float(row['delta_RH_pp']),100*(mean-base))
            self.assertAlmostEqual(float(row['continuous_exceedance']),np.average(np.maximum(rh-1,0),weights=v))
            self.assertAlmostEqual(float(row['supersaturated_volume_fraction']),v[rh>1].sum()/v.sum())
            self.assertLessEqual(abs(float(row['mass_residual_mol_per_s'])),float(row['mass_tolerance_mol_per_s']))
            self.assertLessEqual(float(row['local_residual_max_mol_per_s']),float(row['mass_tolerance_mol_per_s']))
            selected=[x for x in mouths if x['group']==group and float(x['multiplier'])==mult]
            self.assertEqual(len(selected),4)
            total=sum(float(x['outward_mol_per_s']) for x in selected)
            self.assertAlmostEqual(total/float(row['generation_mol_per_s'])*100,float(row['groove_discharge_percent']))

    def test_rankings_and_output_integrity(self):
        for row in read(r.OUTPUT/'sensitivity_ranking.csv'):
            cases={float(x['multiplier']):x for x in self.rows if x['group']==row['group']}
            expected=(float(cases[2][row['metric']])-float(cases[.5][row['metric']]))/np.log(4)
            self.assertAlmostEqual(float(row['sensitivity_per_ln_multiplier']),expected)
        provenance=json.loads((r.OUTPUT/'provenance.json').read_text())
        self.assertTrue(provenance['protected_outputs_unchanged'])
        self.assertTrue(all(r.sha256(p)==h for p,h in provenance['protected_sha256'].items()))
        self.assertEqual(len(list(r.OUTPUT.glob('Figure_*.png'))),4)
        self.assertEqual(len(list(r.OUTPUT.glob('Figure_*.svg'))),4)

    def test_plot_rebuild_uses_saved_csv_only(self):
        from openpnm_project.plotting.bpp_microgroove_resistance_audit_840um import plot
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for name in ('sensitivity_cases.csv','isolated_groove_benchmark.csv'):
                shutil.copy2(r.OUTPUT/name,folder/name)
            with patch.object(r.op.algorithms.FickianDiffusion,'run',side_effect=AssertionError('Plotting called solver')),patch.object(r.op.algorithms.FourierConduction,'run',side_effect=AssertionError('Plotting called solver')):
                plot(folder)
            for png in folder.glob('Figure_*.png'):
                self.assertEqual(r.sha256(png),r.sha256(r.OUTPUT/png.name))
