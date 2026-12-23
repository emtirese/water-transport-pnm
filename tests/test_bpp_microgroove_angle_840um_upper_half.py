"""Upper-half plane-average postprocessing checks, without simulation runs."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op
from openpnm_project.plotting import bpp_microgroove_angle_840um_upper_half as p

SOURCE=Path(p.__file__).resolve().parents[2]/'outputs/structured_main/manual_reference_case/micro_groove/g2d_angle_comparison_840um'


class UpperHalfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays={}
        for name in p.CASES:
            with np.load(SOURCE/(name+'.npz'),allow_pickle=False) as f:
                cls.arrays[name]={k:f[k].copy() for k in ('coords','pore_gdl','pore_groove','pore_channel_mouth','pore_volume_m3','relative_humidity')}

    def test_exact_masks_weights_and_direct_average(self):
        rows=p.upper_half_profiles(self.arrays)
        self.assertEqual(len(rows),120)
        for row in rows:
            a=self.arrays[row['case']]
            mask=a['pore_gdl']&np.isclose(a['coords'][:,1],row['y_m'],atol=1e-15,rtol=0)&(a['coords'][:,2]>160e-6)&(a['coords'][:,2]<320e-6)
            self.assertEqual(mask.sum(),84)
            self.assertFalse(np.any(mask&(a['pore_groove']|a['pore_channel_mouth'])))
            w=a['pore_volume_m3'][mask];self.assertAlmostEqual(row['normalized_weight_sum'],1)
            self.assertAlmostEqual(row['mean_RH'],np.sum(w*a['relative_humidity'][mask])/w.sum(),places=14)
            self.assertAlmostEqual(row['delta_RH_pp'],100*(row['mean_RH']-row['flat_mean_RH']),places=14)

    def test_delta_signs_and_synthetic_nodes_excluded(self):
        arrays=deepcopy(self.arrays)
        for name in p.CASES:
            arrays[name]['relative_humidity'][:]=1
            arrays[name]['relative_humidity'][~arrays[name]['pore_gdl']]=1e6
        arrays[p.CASES[1]]['relative_humidity'][arrays[p.CASES[1]]['pore_gdl']]=1.1
        arrays[p.CASES[2]]['relative_humidity'][arrays[p.CASES[2]]['pore_gdl']]=.9
        for row in p.upper_half_profiles(arrays):
            self.assertAlmostEqual(row['delta_RH_pp'],{p.CASES[0]:0,p.CASES[1]:10,p.CASES[2]:-10,p.CASES[3]:0}[row['case']])

    def test_mismatched_weights_or_geometry_rejected(self):
        for key in ('pore_volume_m3','coords'):
            arrays=deepcopy(self.arrays)
            arrays[p.CASES[1]][key][0]*=1.1
            with self.assertRaises(AssertionError):p.upper_half_profiles(arrays)

    def test_read_only_solver_free_plotting(self):
        import hashlib
        paths=list(SOURCE.glob('*.npz'))+list(SOURCE.glob('*_lateral.csv'))
        digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        before={path:digest(path) for path in paths}
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(op.algorithms.FickianDiffusion,'run',side_effect=AssertionError('No solver allowed')),patch.object(op.algorithms.FourierConduction,'run',side_effect=AssertionError('No solver allowed')):
                result=p.plot_figure2(SOURCE,temp)
            self.assertEqual(len(result),5)
            self.assertTrue(all(path.stat().st_size>1000 for path in result))
        self.assertEqual(before,{path:digest(path) for path in paths})
