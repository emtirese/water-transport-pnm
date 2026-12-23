"""Focused opt-in study checks; no solver execution in these tests."""
import json
import unittest
import numpy as np
from openpnm_project.diagnostics import bpp_microgroove_g2d_realization_robustness as r
from openpnm_project.plotting.bpp_microgroove_g2d_realization_robustness import read


class RobustnessTests(unittest.TestCase):
    def test_statistics(self):
        stats = r.statistics(np.array([1.,2.,3.]))
        self.assertEqual(stats['mean_m'],2)
        self.assertEqual(stats['median_m'],2)

    def test_distinct_seeds(self):
        self.assertEqual(len({int(r.config_inputs()[1]['network']['rng_seed']),101,202}),3)

    def test_reproducible_networks_and_saved_pair(self):
        originals=[]
        for rid,seed in (('R0',42),('R1',101),('R2',202)):
            pair=r.build_pair(seed)
            self.assertTrue(all(pair['gdl_array_equality'].values()))
            pn=pair['flat']['network']
            with np.load(r.OUTPUT/(rid+'_C0_Flat.npz')) as saved:
                np.testing.assert_array_equal(pn['pore.diameter'],saved['pore_diameter_m'])
                originals.append(pn['pore.diameter'].copy())
            flat=r.spatial.load_saved_case(r.OUTPUT/(rid+'_C0_Flat.npz'))
            grooved=r.spatial.load_saved_case(r.OUTPUT/(rid+'_C3_Open50.npz'))
            self.assertTrue(all(r.spatial.verify_identity(flat,grooved).values()))
            weights=r.spatial.build_spatial_weights(grooved,r.g.OUTPUT.parent/'gdl_top_control_areas.csv')
            _,lateral,regional=r.spatial.evaluate({'C0_Flat':flat,'C3_Open50':grooved},weights)
            rows=read(r.OUTPUT/'paired_metrics_by_seed.csv')
            metric=next(row for row in rows if row['realization']==rid)
            self.assertAlmostEqual(float(metric['M2_delta_RH_pp']),regional[0]['delta_RH_percentage_points'])
            self.assertAlmostEqual(float(metric['M3_delta_supersaturated_volume_pp']),regional[0]['delta_supersaturated_volume_fraction_percentage_points'])
        for i in range(3):
            for j in range(i):self.assertFalse(np.array_equal(originals[i],originals[j]))

    def test_six_saved_checks(self):
        verification = json.loads((r.OUTPUT/'verification.json').read_text())
        self.assertEqual(verification['status'],'PASS')
        self.assertEqual(len(verification['checks']),6)
        self.assertTrue(all(all(c.values()) for c in verification['checks'].values()))
        self.assertEqual(verification['solver_counts']['FourierConduction.run'],6)
        self.assertEqual(verification['solver_counts']['FickianDiffusion.run'],6)

    def test_saved_metrics_and_profiles(self):
        metrics = read(r.OUTPUT/'paired_metrics_by_seed.csv')
        profiles = read(r.OUTPUT/'delta_RH_y_by_seed.csv')
        self.assertEqual(len(metrics),3)
        self.assertEqual(len(profiles),180)
        for row in profiles:
            self.assertAlmostEqual(float(row['delta_RH_pp']),100*(float(row['grooved_RH'])-float(row['flat_RH'])))
        for row in metrics:
            rid=row['realization']
            with np.load(r.OUTPUT/(rid+'_C3_Open50.npz')) as a:
                meta=json.loads(a['metadata_json'].item())
                self.assertAlmostEqual(float(row['M1_groove_removal_percent']),100*meta['summary']['groove_outlet_mol_per_s']/meta['summary']['generation_mol_per_s'])
        ensemble = read(r.OUTPUT/'delta_RH_y_ensemble_summary.csv')
        self.assertEqual(len(ensemble),60)
        for row in ensemble:
            values=[float(p['delta_RH_pp']) for p in profiles if p['layer']==row['layer'] and p['y_um']==row['y_um']]
            self.assertEqual(len(values),3)
            self.assertAlmostEqual(float(row['mean_delta_RH_pp']),np.mean(values))

    def test_replay_and_integrity(self):
        replay=json.loads((r.OUTPUT/'baseline_replay_comparison.json').read_text())
        self.assertTrue(all(v['status']=='PASS' for v in replay.values()))
        provenance=json.loads((r.OUTPUT/'provenance.json').read_text())
        self.assertTrue(provenance['protected_files_unchanged'])
        self.assertTrue(all(r.spatial.sha256(p)==h for p,h in provenance['protected_sha256'].items()))
