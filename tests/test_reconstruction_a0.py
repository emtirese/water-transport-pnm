"""Reconstruction checks against saved case data, independent of transport solvers."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pnm_visualization.reconstruction_data import (CASES,SOURCE,load_geometry,read,snapshot,
                                                   verified_fixture_constants)
from pnm_visualization.reconstruction_export import validate_export,validate_physics,write_vtp


class ReconstructionEvidence(unittest.TestCase):
    def test_exact_vtp_round_trip_all_original_stages(self):
        fixture = verified_fixture_constants()
        with tempfile.TemporaryDirectory() as work:
            for case,definition in CASES.items():
                source = SOURCE/f"{case.upper()}.json"
                raw = read(source)["evidence"]
                for idx,frame in enumerate(definition.frames):
                    with self.subTest(case=case,stage=frame[0]):
                        snap = snapshot(case,raw,frame,fixture,source)
                        out = Path(work)/f"{case}-{idx}.vtp"
                        write_vtp(out,snap)
                        self.assertTrue(validate_export(snap,out)["exact_geometry_and_arrays"])
                        validate_physics(snap)
                        geom = load_geometry(out)
                        np.testing.assert_array_equal(geom.coords,snap.geometry.coords)
                        np.testing.assert_array_equal(geom.conns,snap.geometry.conns)

    def test_empty_storage_is_distinct_from_missing_physics(self):
        path = SOURCE/"V09.json"
        fixture = verified_fixture_constants()
        depleted = snapshot("v09",read(path)["evidence"],CASES["v09"].frames[-1],fixture,path)
        self.assertTrue(validate_physics(depleted)["physically_empty"])
        path = SOURCE/"V01.json"
        geometry_only = snapshot("v01",read(path)["evidence"],CASES["v01"].frames[-1],fixture,path)
        self.assertNotIn("physically_empty",validate_physics(geometry_only))
        self.assertIn("throat.conduit_length",geometry_only.fields)


if __name__=="__main__":
    unittest.main()
