"""Saved-data-only G1.3 visualization checks. Never imports OpenPNM."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/plot_microgroove_ip_milestones.py"
spec=importlib.util.spec_from_file_location("_g13_visualization_cli",SCRIPT)
cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
post=cli.load_postprocessor()
SOURCE=cli.DEFAULT_INPUT
OUTPUT=SOURCE/"milestone_visualizations"


class TestSavedMicrogrooveMilestones(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before=post._source_hashes(SOURCE)
        cls.production_before=post._production_hashes()
        cls.data=post.prepare_visualizations(SOURCE)

    def test_V01_saved_inputs_unchanged(self):
        self.assertEqual(self.before,post._source_hashes(SOURCE))

    def test_V02_no_simulation_imports_and_guard_fails_closed(self):
        self.assertNotIn("openpnm",sys.modules)
        self.assertNotIn("openpnm_project",sys.modules)
        guard=cli.NoSimulationImports()
        with self.assertRaisesRegex(ImportError,"forbidden"):
            guard.find_spec("openpnm.algorithms")
        self.assertEqual(guard.attempts,["openpnm.algorithms"])

    def test_V03_reconstruct_storage_and_seed_inventory(self):
        for state in self.data["states"]:
            if state["status"]!="REACHED":continue
            case=self.data["cases"][state["case"]]
            rebuilt=post.reconstruct_stage(case,state["step"])
            p,t=post.occupancy(case,state["step"])
            total=case["pore_volume_m3"][p].sum()+case["throat_volume_m3"][t].sum()
            self.assertAlmostEqual(total*1e12,rebuilt["total_liquid_volume_m3"]*1e12,places=11)
            self.assertAlmostEqual(rebuilt["initial_seed_volume_m3"]*1e12,.9721000364133439)
            self.assertLess(rebuilt["maximum_volume_reconstruction_residual_m3"],1e-25)
        bad=deepcopy(self.data["cases"]["B1_ideal"])
        bad["pore_volume_m3"][1920]+=1e-10
        with self.assertRaisesRegex(ValueError,"differs from saved progression"):
            post.reconstruct_stage(bad,418)

    def test_V04_first_milestones_and_distinct_zero_volume_mouth_events(self):
        c=self.data["cases"]["B1_ideal"];s=self.data["milestones"][c["name"]]
        # These are regression checks of stored events, not selection inputs.
        expected=(387,388,395,402,417,418,645,659,674)
        self.assertEqual(tuple(s[k] for k in post.PANEL_STAGES),expected)
        self.assertEqual(s["first_left_mouth_breakthrough"],418)
        self.assertEqual(s["first_right_mouth_breakthrough"],419)
        a,b=(post.reconstruct_stage(c,s[k]) for k in ("groove_1_full","first_groove_mouth_breakthrough"))
        self.assertEqual(a["added_invaded_volume_m3"],b["added_invaded_volume_m3"])
        self.assertFalse(a["channel_mouth_breakthrough"]);self.assertTrue(b["channel_mouth_breakthrough"])
        self.assertAlmostEqual(post.reconstruct_stage(c,s["groove_1_25_percent"])["groove_1_saturation"],8/30)
        for name in cli.CASES:
            steps=self.data["milestones"][name]
            self.assertTrue(all(v is not None for v in steps.values()))
        self.assertTrue(all(v is None for v in self.data["milestones"]["B0_blocked"].values()))

    def test_V05_matches_nearest_saved_added_volume(self):
        flat=self.data["cases"]["A_flat"]
        for row in self.data["comparisons"]:
            a,b=row["flat"],row["grooved"]
            values=flat["progress"]["added_invaded_volume_m3"]
            expected=int(np.argmin(abs(values-b["added_invaded_volume_m3"])))
            self.assertEqual(a["step"],int(flat["progress"]["step"][expected]))
            self.assertAlmostEqual(a["volume_mismatch_m3"]*1e12,(a["added_invaded_volume_m3"]-b["added_invaded_volume_m3"])*1e12)
        unreachable=post.nearest_stage(flat,100e-12)
        self.assertEqual(unreachable["match_status"],"TARGET_NOT_REACHABLE")

    def test_V06_paths_use_saved_invaded_connectivity(self):
        for key,path in self.data["paths"].items():
            name=key.removesuffix("_entry").removesuffix("_mouth")
            case=self.data["cases"][name]
            self.assertEqual(path["source"],"saved CSV witness")
            self.assertTrue(post.validate_path(case,path["step"],path))
        c=self.data["cases"]["B1_ideal"];path=deepcopy(self.data["paths"]["B1_ideal_mouth"])
        path["throats"][0]=0
        with self.assertRaises(ValueError):post.validate_path(c,path["step"],path)
        types=c["throat_interface"][self.data["paths"]["B1_ideal_mouth"]["throats"]]
        self.assertTrue(types.any())
        self.assertTrue(c["throat_axial"][self.data["paths"]["B1_ideal_mouth"]["throats"]].any())
        self.assertTrue(c["throat_mouth"][self.data["paths"]["B1_ideal_mouth"]["throats"]].any())

    def test_V07_geometry_is_saved_and_identical_for_matched_cases(self):
        flat=self.data["cases"]["A_flat"]
        for case in self.data["cases"].values():
            np.testing.assert_array_equal(case["coords"][case["pore_gdl"]],flat["coords"])
            np.testing.assert_array_equal(case["conns"][case["throat_gdl"]],flat["conns"])
        np.testing.assert_allclose(post._bounds(flat),[[0,320],[0,1200],[0,320]],atol=1e-10)
        for g in self.data["cases"]["B1_ideal"]["metadata"]["groove_geometry"]:
            self.assertIn(round(g["x_center_m"]*1e6),(90,230))

    def test_V08_production_files_and_previous_results_unchanged(self):
        self.assertEqual(self.production_before,post._production_hashes())
        self.assertEqual(self.before,post._source_hashes(SOURCE))

    def test_V09_repeatable_state_and_labels_without_input_mutation(self):
        before={name:{k:v.copy() for k,v in c.items() if isinstance(v,np.ndarray)} for name,c in self.data["cases"].items()}
        repeated=post.prepare_visualizations(SOURCE)
        self.assertEqual(self.data["states"],repeated["states"])
        for name,c in self.data["cases"].items():
            for k,v in before[name].items():np.testing.assert_array_equal(c[k],v)

    def test_V10_standalone_command_creates_six_PNGs_then_exits(self):
        old=json.loads((OUTPUT/"visualization_verification.json").read_text()) if (OUTPUT/"visualization_verification.json").is_file() else None
        result=subprocess.run([sys.executable,str(SCRIPT),"--run-once","--case","B1_ideal"],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        verification=json.loads((OUTPUT/"visualization_verification.json").read_text())
        self.assertEqual(verification["status"],"PASS")
        self.assertTrue(all(verification["checks"].values()))
        self.assertFalse(verification["openpnm_imported"])
        self.assertEqual(verification["blocked_simulation_import_attempts"],[])
        self.assertEqual(len(verification["plots"]),6)
        for filename in verification["plots"]:
            self.assertGreater((OUTPUT/filename).stat().st_size,10000)
        if old:self.assertEqual(old["V9_stage_and_label_signature_sha256"],verification["V9_stage_and_label_signature_sha256"])
        self.assertEqual(self.before,post._source_hashes(SOURCE))

    def test_import_and_no_flag_are_inactive_and_missing_input_fails_clearly(self):
        # The parent unittest logger can be writing a TXT log concurrently;
        # compare the actual visualization artifacts, not that live test log.
        artifacts=lambda:{k:v for k,v in post._source_hashes(OUTPUT).items() if Path(k).suffix in (".png",".json",".csv",".md")}
        before=artifacts()
        result=subprocess.run([sys.executable,str(SCRIPT)],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr);self.assertIn("inactive",result.stdout)
        self.assertEqual(before,artifacts())
        result=subprocess.run([sys.executable,str(SCRIPT),"--run-once","--input-dir",str(OUTPUT/"missing_input")],
                              cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn("does not exist",result.stderr)
        with self.assertRaisesRegex(FileNotFoundError,"Required saved dataset"):
            post.load_case(OUTPUT,"B1_ideal")

    def test_secondary_unreachable_flat_target_is_explicit_and_event_aligned(self):
        secondary=post.prepare_visualizations(SOURCE,"B2_interface_1")
        invalid=[r for r in secondary["comparisons"] if r["flat"]["match_status"]=="TARGET_NOT_REACHABLE"]
        self.assertEqual(len(invalid),1)
        aligned=secondary["event_aligned_comparisons"]
        self.assertEqual(aligned[0]["milestone"],"both_grooves_full")
        self.assertEqual(len(aligned[0]["states"]),4)
        self.assertGreater(np.ptp([r["added_invaded_volume_m3"] for r in aligned[0]["states"]]),1e-12)
        self.assertTrue(all("NOT_equal_volume" in r["stage"] for r in aligned[0]["states"]))


if __name__=="__main__":unittest.main()
