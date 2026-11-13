"""G1.3 T1–T14, isolated from production physics; T14 runs separately below."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import bpp_microgroove_ip_diagnostic as g13


class TestMicrogrooveIPDiagnostic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial_projects = set(op.Workspace().keys())
        cls.before = g13.protected_hashes()
        cls.calls = {}
        with g13.monitor_forbidden_calls(cls.calls):
            cls.experiment = g13.evaluate_experiment()
        cls.cases = cls.experiment["cases"]

    @classmethod
    def tearDownClass(cls):
        workspace = op.Workspace()
        for name in list(workspace.keys()):
            if name not in cls.initial_projects:
                workspace.close_project(workspace[name])

    def test_T01_original_GDL_is_identical(self):
        e = self.experiment
        self.assertTrue(all(e["verification"]["paired_gdl_array_equality"].values()))
        self.assertEqual((len(self.cases[0]["coords"]), len(self.cases[0]["conns"])), (1920,5216))
        self.assertEqual((len(self.cases[2]["coords"]), len(self.cases[2]["conns"])), (1984,5422))
        for c in self.cases:
            self.assertTrue(c["original_gdl_arrays_identical"])
            np.testing.assert_array_equal(c["coords"][:1920], self.cases[0]["coords"])
            np.testing.assert_array_equal(c["conns"][:5216], self.cases[0]["conns"])

    def test_T02_original_capillary_pressures_unchanged(self):
        pc = self.cases[0]["entry_pressure_pa"]
        for c in self.cases:
            np.testing.assert_array_equal(c["entry_pressure_pa"][c["throat_gdl"]], pc)
        self.assertEqual(self.experiment["capillary"]["capillary_pressure_model_active"], "washburn")
        self.assertEqual(self.experiment["capillary"]["temperature_k"], 350.15)
        self.assertEqual(self.experiment["capillary"]["contact_angle_deg"], 98)
        self.assertAlmostEqual(self.experiment["capillary"]["reference_pressure_pa"], np.median(pc[pc>0]))

    def test_T03_blocked_control_and_exact_tie_policy(self):
        a,b = self.cases[:2]
        self.assertTrue(all(self.experiment["verification"]["blocked_control"].values()))
        self.assertLess(len(np.unique(a["entry_pressure_pa"])),len(a["entry_pressure_pa"]))
        for s in [r for r in self.experiment["comparisons"] if r["case"]==a["name"] and r["comparison"]=="matched_added_volume"]:
            bs=next(r for r in self.experiment["comparisons"] if r["case"]==b["name"] and r.get("fraction")==s["fraction"])
            np.testing.assert_array_equal(a["pore_sequence"]<=s["step"],b["pore_sequence"][:1920]<=bs["step"])
            self.assertEqual(s["gdl_liquid_volume_m3"],bs["gdl_liquid_volume_m3"])
        ranks=g13.pressure_priority(np.array([2.,1.,1.,0.]),np.array([0,2,1,3]))
        np.testing.assert_array_equal(np.argsort(ranks),[3,2,1,0])

    def test_T04_complete_finite_category_pressures_and_validation(self):
        ref=self.experiment["capillary"]["reference_pressure_pa"]
        for c in self.cases:
            self.assertTrue(np.isfinite(c["entry_pressure_pa"]).all())
            for key,factor in (("throat_interface","interface_factor"),("throat_axial","axial_factor"),("throat_mouth","mouth_factor")):
                np.testing.assert_array_equal(c["entry_pressure_pa"][c[key]],c[factor]*ref)
        for factor in (np.nan,np.inf,-1):
            cfg=g13.diagnostic_config();cfg["groove_axial_entry_pressure_factor"]=factor
            with self.assertRaisesRegex(ValueError,"finite and non-negative"):g13.validate_config(cfg)
        from openpnm_project.geometry.bpp_microgrooves import build_paired_microgroove_geometry
        pair=build_paired_microgroove_geometry()
        def zero(config,bundle,water):
            water["throat.entry_pressure"]=0.
            return {}
        with patch.object(g13,"assign_capillary_entry_pressure",side_effect=zero):
            with self.assertRaisesRegex(ValueError,"No positive GDL entry pressure"):g13.original_capillary_pressures(pair["flat"])

    def test_T05_inlets_are_only_original_bottom(self):
        a=self.cases[0]
        self.assertEqual(len(a["inlets"]),240)
        for c in self.cases:
            np.testing.assert_array_equal(c["inlets"],a["inlets"])
            np.testing.assert_array_equal(np.flatnonzero(c["pore_sequence"]==0),a["inlets"])
            self.assertTrue(np.allclose(c["coords"][c["inlets"],2],20e-6))
            self.assertTrue(c["pore_gdl"][c["inlets"]].all())

    def test_T06_all_invaded_nodes_connected(self):
        for c in self.cases:
            self.assertTrue(g13.verify_case(c)["all_invaded_nodes_connected_at_invasion"])
            for ev in c["events"].values():
                if ev["status"]!="REACHED":continue
                path=ev["witness_path"]
                self.assertIn(path["pores"][0],c["inlets"])
                self.assertEqual(len(path["pores"]),len(path["throats"])+1)
                for i,j,t in zip(path["pores"][:-1],path["pores"][1:],path["throats"]):
                    self.assertEqual(set((i,j)),set(c["conns"][t]))
                    self.assertLessEqual(c["throat_sequence"][t],ev["step"])

    def test_T07_storage_seed_inventory_no_removal(self):
        for c in self.cases:
            p=c["progress"]
            np.testing.assert_allclose(p["total_liquid_volume_m3"],p["gdl_liquid_volume_m3"]+p["groove_liquid_volume_m3"],rtol=1e-13,atol=1e-27)
            self.assertGreater(c["initial_seed_volume_m3"],0)
            self.assertAlmostEqual(c["initial_seed_volume_m3"]*1e12,.9721000364133439)
            self.assertLess(abs(p["added_invaded_volume_m3"][0]),1e-25)
            self.assertTrue(np.all(np.diff(p["added_invaded_volume_m3"])>=-1e-26))
            self.assertTrue(np.all(c["throat_volume_m3"][~c["throat_gdl"]]==0))
            self.assertTrue(np.all(c["pore_volume_m3"][c["mouth_left"]|c["mouth_right"]]==0))
            self.assertTrue(np.all(p["removed_liquid_volume_m3"]==0))

    def test_T08_events_first_connected_and_pressure_envelope(self):
        for c in self.cases:
            for name,ev in c["events"].items():
                if ev["status"]!="REACHED":continue
                s=ev["step"];ts=c["throat_sequence"]
                self.assertEqual(ev["pressure_envelope_pa"],np.max(c["entry_pressure_pa"][(ts>=0)&(ts<=s)]))
                if name=="first_direct_GDL_channel_breakthrough":
                    self.assertIsNone(g13.connected_path(c,s-1,c["top_channel"],gdl_only=True))
                    self.assertTrue(all(c["throat_gdl"][ev["witness_path"]["throats"]]))
                if name=="first_any_channel_breakthrough":
                    targets=np.r_[c["top_channel"],np.flatnonzero(c["mouth_left"]|c["mouth_right"])]
                    self.assertIsNone(g13.connected_path(c,s-1,targets))
        # Explicit toy regression: a top-channel GDL pore can be reached via a
        # groove before a GDL-only path, even before a mouth node is invaded.
        c=deepcopy(self.cases[0])
        c.update(name="toy_indirect",coords=np.zeros((4,3)),conns=np.array([[0,2],[2,1],[0,3],[3,1]]),
                 pore_sequence=np.array([0,2,1,3]),throat_sequence=np.array([1,2,3,4]),
                 inlets=np.array([0]),top_channel=np.array([1]),pore_gdl=np.array([1,1,0,1],bool),
                 throat_gdl=np.array([0,0,1,1],bool),pore_groove=np.array([0,0,1,0],bool),
                 throat_interface=np.array([1,1,0,0],bool),throat_axial=np.zeros(4,bool),
                 mouth_left=np.zeros(4,bool),mouth_right=np.zeros(4,bool),
                 pore_volume_m3=np.ones(4),throat_volume_m3=np.zeros(4),groove_id=np.array([-1,-1,0,-1]),
                 entry_pressure_pa=np.arange(1,5.))
        c["coords"][:,1]=.0005
        g13._progress(c);g13._events(c)
        self.assertEqual(c["events"]["first_any_channel_breakthrough"]["step"],2)
        self.assertEqual(c["events"]["first_direct_GDL_channel_breakthrough"]["step"],4)

    def test_T09_sensitivity_changes_assigned_barriers_not_required_outcome(self):
        finite=self.cases[3:]
        entries=[np.unique(c["entry_pressure_pa"][c["throat_interface"]]).item() for c in finite]
        self.assertTrue(np.all(np.diff(entries)>0))
        self.assertEqual([c["interface_factor"] for c in finite],[.25,1,4])

    def test_T10_refinement_preserves_GDL_and_rectangular_volume(self):
        rows=self.experiment["refinements"]
        self.assertEqual([r["segments_per_groove"] for r in rows],[15,30,60])
        for r in rows:
            c=r["case"]
            self.assertTrue(c["original_gdl_arrays_identical"])
            self.assertEqual(int(c["pore_groove"].sum()),2*r["segments_per_groove"])
            self.assertAlmostEqual(c["groove_void_volume_m3"]*1e12,3.072,places=11)
            self.assertEqual(c["events"]["first_any_channel_breakthrough"]["status"],"REACHED")

    def test_T11_forbidden_calls_not_executed_and_guard_is_effective(self):
        self.assertTrue(self.calls)
        self.assertTrue(all(v==0 for v in self.calls.values()))
        calls={}
        with g13.monitor_forbidden_calls(calls):
            with self.assertRaisesRegex(RuntimeError,"Forbidden"):
                op.algorithms.FickianDiffusion.run(None)
        self.assertEqual(calls["FickianDiffusion.run"],1)

    def test_T12_import_and_no_flag_do_not_run_or_rewrite(self):
        before=g13.protected_hashes()
        manifest=g13.OUTPUT/"run_manifest.json"
        prior=manifest.read_bytes() if manifest.exists() else None
        commands=[[sys.executable,"-c","import openpnm as op;from openpnm_project.diagnostics import bpp_microgroove_ip_diagnostic;assert len(op.Workspace())==0"],
                  [sys.executable,"scripts/run_microgroove_ip_test.py"]]
        for cmd in commands:
            result=subprocess.run(cmd,cwd=g13.ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(prior,manifest.read_bytes() if manifest.exists() else None)
        self.assertEqual(before,g13.protected_hashes())
        self.assertEqual(self.before,g13.protected_hashes())
        readiness=json.loads((g13.ROOT/g13.OUTPUT_RELATIVE/"g1_2_readiness/readiness_summary.json").read_text())
        self.assertFalse(readiness["transport_ready"])

    def test_T13_invalid_subprocess_cleanup_then_valid_subprocess(self):
        cmd=[sys.executable,"scripts/run_microgroove_ip_test.py","--run-once","--no-plots"]
        result=subprocess.run(cmd+["--axial-factor","-1"],cwd=g13.ROOT,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("finite and non-negative",result.stderr)
        manifest=json.loads((g13.OUTPUT/"run_manifest.json").read_text())
        self.assertEqual(manifest["run_status"],"FAIL")
        self.assertTrue(manifest["automatic_test_deactivation"])
        self.assertFalse(manifest["production_files_modified"])
        result=subprocess.run(cmd,cwd=g13.ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        manifest=json.loads((g13.OUTPUT/"run_manifest.json").read_text())
        self.assertEqual(manifest["run_status"],"PASS")
        self.assertTrue(manifest["automatic_test_deactivation"])
        self.assertFalse(manifest["production_files_modified"])

    def test_plots_are_results_only_and_create_eight_files(self):
        from openpnm_project.plotting.bpp_microgroove_ip_diagnostic import plot_experiment
        before={c["name"]:{k:v.copy() for k,v in c.items() if isinstance(v,np.ndarray)} for c in self.cases}
        with patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError("Plot called IP")):
            files=plot_experiment(self.experiment,g13.OUTPUT)
        self.assertEqual(len(files),8)
        self.assertTrue(all(p.is_file() and p.stat().st_size>10000 for p in files))
        for c in self.cases:
            for k,v in before[c["name"]].items():np.testing.assert_array_equal(c[k],v)


class TestG13SeparateProductionRegression(unittest.TestCase):
    def test_T14_existing_network_and_production_regressions(self):
        """Separate subprocesses; production solvers allowed here, never in G1.3."""
        records=[]
        for pattern in ("test_network_geometry.py","test_reference_case_regression.py"):
            result=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p",pattern,"-v"],
                                  cwd=g13.ROOT,capture_output=True,text=True)
            records.append({"test":pattern,"returncode":result.returncode,"stdout":result.stdout,"stderr":result.stderr})
        g13.OUTPUT.mkdir(parents=True,exist_ok=True)
        (g13.OUTPUT/"main_regression_test_results.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
        self.assertTrue(all(r["returncode"]==0 for r in records),str(records))


if __name__=="__main__":
    unittest.main()
