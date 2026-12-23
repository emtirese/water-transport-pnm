"""Independent algebra and topology oracles for the prescribed experiment."""
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op

from openpnm_project.diagnostics.reduced_step12c_pre import (
    fixture_case, segment_resistances, synthetic_experiment, export_comparison, load_comparison,
    pair_values, run_comparison,
)


def check_sweep(row):
    """Series/port oracle uses inputs directly, never the front helper."""
    s = row["saturation"]
    ra,rt,rj = row["resistances_source_throat_target_s_per_mol"]
    np.testing.assert_allclose(
        row["lengths_in_endpoint_order_m"],np.array(row["diameters_in_endpoint_order_m"])**2 *
        np.array(row["coefficients_in_endpoint_order_mol_per_m_s"])*np.array([ra,rt,rj]),rtol=3e-15,atol=0)
    re = 1/row["dry_g"][1]
    a,b = (row["models"][key] for key in ("A","B"))
    for name,model in (("A",a),("B",b)):
        assert model["status"]=="supported", model
        resistance = (0 if s==1 else (ra+rt+rj if name=="A" or s==0 else (1-s)*rt+rj))
        drive = model["xs"][model["exchange_port"]]-row["boundary"]["channel_log_xb"]
        expected = drive/(re+resistance)
        abs_bound = 16*np.finfo(float).eps*max(row["dry_g"])*max(abs(v) for v in model["xs"])
        np.testing.assert_allclose(model["source_owner_net_mol_per_s"],expected,rtol=2e-13,atol=abs_bound)
        if name=="B" and 0<s<1:
            np.testing.assert_allclose(model["front_g"],1/resistance,rtol=3e-15)
            assert [0,1] not in model["conns"] and [row["target"],3] in model["conns"]
        np.testing.assert_allclose(model["x"][row["target"]],
            row["boundary"]["channel_log_xb"]+expected*re,rtol=3e-15,atol=1e-16)


class FrontDiagnostic(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        self.assertEqual(self.projects,set(op.Workspace()))

    def test_isothermal_sweep_independent_oracle(self):
        rows = synthetic_experiment()
        sweep = [row for row in rows if row["label"].startswith(("access_","throat_"))]
        self.assertEqual(len(sweep),66)
        for row in sweep:
            check_sweep(row)
        end = [row for row in sweep if row["context"]["partition"]=="throat" and row["context"]["driving_sign_requested"]==1]
        q_start,q_near,q_end = [end[i]["models"]["B"]["source_owner_net_mol_per_s"] for i in (0,-2,-1)]
        self.assertGreater(end[1]["models"]["B"]["source_owner_net_mol_per_s"],q_start)
        self.assertGreater(q_end,q_near)
        self.assertEqual(end[-1]["models"]["B"]["g"][0],0.)
        self.assertEqual(end[-1]["models"]["B"]["interfaces"][0]["original_pore"],1)

    def test_scratch_order_and_orientation_and_source_branch(self):
        normal = fixture_case("normal",.5)
        for options in ({"reverse":True},{"reorder":True}):
            candidate = fixture_case("variant",.5,**options)
            for name in ("A","B"):
                self.assertAlmostEqual(normal["models"][name]["source_owner_net_mol_per_s"]*1e12,
                                       candidate["models"][name]["source_owner_net_mol_per_s"]*1e12,places=10)
        branch = fixture_case("branch",.5,source_branch=True)
        b = branch["models"]["B"]
        self.assertEqual({row["original_pore"] for row in b["interfaces"]},{0,None})
        source,front = sorted(b["interfaces"],key=lambda row:row["node"])
        expected = (b["xs"][0]-branch["boundary"]["channel_log_xb"])*branch["dry_g"][2]
        self.assertAlmostEqual(source["q_mol_per_s"]*1e12,expected*1e12,places=10)
        self.assertNotEqual(front["key"],source["key"])

    def test_temperature_and_separate_partial_target_flux(self):
        for reverse in (False,True):
            row = fixture_case("signed",.5,nonisothermal=True,reverse=reverse)
            self.assertGreater(row["models"]["A"]["source_owner_net_mol_per_s"],0)
            self.assertGreater(row["models"]["B"]["source_owner_net_mol_per_s"],0)
            self.assertLess(row["models"]["B_thermal"]["source_owner_net_mol_per_s"],0)
            b = row["models"]["B_thermal"]
            self.assertTrue(min(row["temperature_k"]) < b["front_temperature_k"] < max(row["temperature_k"]))
            two = fixture_case("two",.5,nonisothermal=True,target="partial",source_branch=True,reverse=reverse)
            for model in two["models"].values():
                self.assertEqual(set(model["identities"]),{"owner:71","owner:93"})
                ri,rt,rj = two["resistances_source_throat_target_s_per_mol"]
                conductance = model.get("front_g",1/(ri+rt+rj))
                x_target = model["xs"][two["target"]]
                exchange = conductance*(model["comparison_exchange_potential"]-x_target)
                reservoir = two["boundary"]["channel_log_xb"]
                expected_target = two["dry_g"][1]*(x_target-reservoir)-exchange
                expected_source = two["dry_g"][2]*(model["xs"][two["source"]]-reservoir)+exchange
                np.testing.assert_allclose([model["identities"]["owner:71"]["net"],model["identities"]["owner:93"]["net"]],
                                           [expected_source,expected_target],rtol=1e-13,atol=1e-25)
            self.assertFalse(any(two["state"]["throat.liquid_connected"]))

    def test_complementarity_dry_source_and_water_generation(self):
        cold = fixture_case("activate",.5,eligible=True,nonisothermal=True,cold_target=True)
        warm = fixture_case("release",.5,eligible=True,sign=-1)
        for name in ("A","B","B_thermal"):
            solution = cold["models"][name]
            self.assertIn(1,solution["empty_active"])
            self.assertGreater(solution["identities"]["nucleus:1"]["net"],0)
        for solution in warm["models"].values():
            self.assertNotIn(1,solution["active"])
            self.assertTrue(any(event.get("released",len(event.get("release",[]))) for event in solution["history"]))
        dry = fixture_case("dry",0,dry_source=True)
        self.assertFalse(dry["models"]["A"]["active"])
        self.assertEqual(dry["models"]["A"]["g"],dry["dry_g"])
        fed = fixture_case("fed",.5,sign=-1,source_rate=3e-10)
        for solution in fed["models"].values():
            self.assertEqual(solution["audit"]["generation"],3e-10)
            self.assertLessEqual(abs(solution["audit"]["vapor_residual"]),solution["audit"]["domain_tolerance"])

    def test_explicit_unsupported_and_contact_control(self):
        for target,s in (("isolated",.5),("unresolved",.5),("ambiguous",1.)):
            record = fixture_case("blocked",s,target=target)
            self.assertTrue(all(v["status"]=="blocked" for v in record["models"].values()))
            self.assertGreater(record["state"]["throat.liquid_volume"][0],0)
            self.assertIsNone(pair_values(record)["relative_to_abs_A"])
        gap = fixture_case("gap",.5,target="full",source_branch=True)
        self.assertEqual(gap["models"]["A"]["status"],"supported")
        self.assertEqual(gap["models"]["B"]["status"],"blocked")
        isolated = fixture_case("singular",.5,singular=True)
        self.assertTrue(all(v["status"]=="blocked" for v in isolated["models"].values()))
        joined = fixture_case("joined",1,target="connected")
        self.assertTrue(joined["state"]["throat.liquid_connected"][0])
        self.assertEqual(set(joined["models"]["A"]["identities"]),{"owner:71"})
        with self.assertRaises(ValueError):
            segment_resistances([1,0,1],[1,1,1],[1,1,1])
        with self.assertRaisesRegex(ValueError,"directional source/target incidence"):
            fixture_case("invalid",.5,invalid_direction=True)

    def test_archive_validation_no_solve_and_tamper(self):
        self.assertIsNone(run_comparison())
        case = fixture_case("saved",.5)
        with tempfile.TemporaryDirectory() as directory:
            p = export_comparison(directory,"test",[case],{})
            with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
                data = load_comparison(p)
                self.assertEqual(data["cases"][0]["case_fingerprint"],case["case_fingerprint"])
                p.write_text(p.read_text(encoding="utf-8").replace('"status": "supported"','"status": "blocked"',1),encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"fingerprint"):
                    load_comparison(p)

