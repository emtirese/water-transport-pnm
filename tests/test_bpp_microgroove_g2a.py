"""G2a F1–F9 property/BC checks. All native .run methods forbidden here.

F10 existing production regressions are executed separately and logged under
g2a_transport_setup, never inside the new grooved preparation guard.
"""
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op

from openpnm_project.geometry import bpp_microgroove_transport_properties as p
from openpnm_project.geometry.bpp_microgrooves import ROOT, add_bpp_microgrooves
from openpnm_project.diagnostics.bpp_microgroove_g2a import no_transport_runs, verify_setup, chain_validation, run_g2a


class TestMicrogrooveG2a(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial_projects=set(op.Workspace().keys())
        cls.guard=no_transport_runs({});cls.guard.__enter__()
        cls.addClassCleanup(cls.guard.__exit__,None,None,None)
        import openpnm_project.steps.case_setup as case_setup
        calls=[];original=case_setup.assign_capillary_entry_pressure
        def capillary(config,bundle,water):
            calls.append(bundle["network"].Np)
            return original(config,bundle,water)
        with patch.object(case_setup,"assign_capillary_entry_pressure",capillary):
            cls.setup=p.build_transport_pair(p.assumed_test_parameters())
        cls.capillary_network_sizes=calls
        cls.a,cls.b=cls.setup["flat"],cls.setup["grooved"]

    @classmethod
    def tearDownClass(cls):
        for name in list(op.Workspace().keys()):
            if name not in cls.initial_projects:op.Workspace().close_project(op.Workspace()[name])

    def setUp(self):
        for c in (self.a,self.b):p.refresh_transport_properties(c,np.full(c["network"].Np,350.15))

    def test_F01_same_original_properties_and_conductances(self):
        v=verify_setup(self.setup)
        self.assertTrue(v["identity"]["vapor_array_equal"])
        self.assertTrue(v["identity"]["thermal_array_equal"])
        self.assertTrue(all(v["identity"]["original_GDL_arrays"].values()))
        self.assertEqual(self.capillary_network_sizes,[1920])
        self.assertEqual((self.a["network"].Np,self.b["network"].Np,self.b["network"].Nt),(1920,1984,5422))
        self.assertTrue(np.isnan(self.b["network"]["pore.diameter"][1920:]).all())
        for prop in p.SHARED_GAS_PROPERTIES:
            self.assertIs(self.b["air"].models[prop+"@all"]["model"],self.setup["reference"]["case"]["air"].models[prop+"@all"]["model"])

    def test_F02_complete_disjoint_categories_and_phase_dimensions(self):
        pn=self.b["network"]
        np.testing.assert_array_equal(np.sum([pn[k] for k in p.CATEGORIES.values()],axis=0),1)
        self.assertEqual([int(pn[k].sum()) for k in p.CATEGORIES.values()],[5216,58,144,4])
        for phase in (self.b["air"],self.b["thermal"]):self.assertIs(phase.network,pn)
        self.assertTrue(np.isfinite(self.b["air"][p.VAPOR]).all())
        self.assertTrue(np.isfinite(self.b["thermal"][p.THERMAL]).all())

    def test_F03_rectangular_cD_area_length_scaling(self):
        c=self.b;pn=c["network"];geom=c["connection_geometry"]
        kv=c["air"]["pore.stagnant_film_transport_coefficient"][0]
        mask=pn["throat.groove_axial"]
        expected=kv*40e-6*80e-6/(geom["length_i_m"][mask]+geom["length_j_m"][mask])
        np.testing.assert_allclose(c["air"][p.VAPOR][mask],expected,rtol=1e-12)
        self.assertEqual(c["property_units"][p.VAPOR],"mol/s (dimensionless X_B)")
        self.assertAlmostEqual(float(p.series_conductance(2,1,1,3,3)),3)
        self.assertAlmostEqual(float(p.series_conductance(4,1,1,3,3)),6)
        self.assertEqual(float(p.series_conductance(0,1,1,3,3)),0)

    def test_F04_axial_and_mouth_series_invariant_15_30_60(self):
        flat=self.setup["pair"]["flat"];out=[]
        for n in (15,30,60):
            if n==30:c=self.b
            else:
                settings={**flat["g1_settings"],"enabled":True,"target_segment_length_m":480e-6/n}
                c=p.assemble_case(add_bpp_microgrooves(flat,settings),self.setup["reference"],p.assumed_test_parameters())
            rows=chain_validation(c);self.assertTrue(all(r["status"]=="PASS" for r in rows))
            out.append(rows[0]["series_conductance_mol_per_s"])
            for r in rows:self.assertAlmostEqual(r["axial_and_two_mouth_length_sum_m"]*1e6,480,places=10)
            pn=c["network"];gids=pn.get("pore.groove_id",np.full(pn.Np,-1))
            chain=(pn["throat.groove_axial"]|pn["throat.groove_channel_mouth"]) & (gids[pn.conns[:,0]]==0)
            kg=c["air"]["pore.thermal_conductivity"][0]
            self.assertAlmostEqual((1/np.sum(1/c["thermal"][p.THERMAL][chain]))/(kg*40e-6*80e-6/480e-6),1,places=12)
        np.testing.assert_allclose(out,out[0],rtol=1e-12)

    def test_F05_explicit_fractions_area_budget_and_closed_interfaces(self):
        bundle=self.setup["pair"]["grooved"];values=[];thermal_values=[]
        for fraction in (.25,.5,1.):
            params=p.assumed_test_parameters();params["gas_open_fraction"]=fraction
            c=p.assemble_case(bundle,self.setup["reference"],params)
            mask=c["network"]["throat.gdl_groove_interface"]
            values.append(c["air"][p.VAPOR][mask].copy())
            thermal_values.append(c["thermal"][p.THERMAL][mask].copy())
            self.assertAlmostEqual(c["gas_interface_budget"]["total_effective_gas_open_area_m2"]*1e12,38400*fraction,places=7)
        self.assertTrue(np.all(values[0]<values[1]));self.assertTrue(np.all(values[1]<values[2]))
        np.testing.assert_array_equal(thermal_values[0],thermal_values[1]);np.testing.assert_array_equal(thermal_values[1],thermal_values[2])
        for bad in (None,-.1,1.1,float("nan"),0):
            params=p.assumed_test_parameters();params["gas_open_fraction"]=bad
            with self.assertRaises(ValueError):p.assemble_case(bundle,self.setup["reference"],params)
        params=p.assumed_test_parameters();params.update(gas_open_fraction=0.,allow_closed_gas_interface=True)
        c=p.prepare_algorithms(p.assemble_case(bundle,self.setup["reference"],params))
        self.assertTrue(np.all(c["air"][p.VAPOR][c["network"]["throat.gdl_groove_interface"]]==0))
        self.assertEqual(p.validate_algorithm(c["vapor_algorithm"],c["air"])["component_count"],3)
        with self.assertRaisesRegex(ValueError,"explicit"):p.build_transport_pair()

    def test_F06_mouth_geometry_full_partial_and_rejection(self):
        c=self.b
        for row in c["mouth_geometry"]:
            self.assertAlmostEqual(row["exposed_opening_area_m2"]*1e12,3200)
            self.assertAlmostEqual(row["terminal_half_length_m"]*1e6,8)
            self.assertEqual(c["network"]["pore.volume"][row["pore_id"]],0)
        flat=self.setup["pair"]["flat"]
        larger=add_bpp_microgrooves(flat,{**flat["g1_settings"],"enabled":True,"groove_width_m":60e-6,"groove_depth_m":120e-6})
        rows=p.mouth_geometry(larger)
        self.assertTrue(all(not r["transport_supported"] for r in rows))
        self.assertAlmostEqual(rows[0]["internal_cross_section_area_m2"]*1e12,7200)
        self.assertAlmostEqual(rows[0]["exposed_opening_area_m2"]*1e12,6000)
        with self.assertRaisesRegex(ValueError,"only the 40x80"):p.assemble_case(larger,self.setup["reference"],p.assumed_test_parameters())

    def test_F07_gas_thermal_and_wall_partition_are_distinct(self):
        c=self.b;pn=c["network"];geom=c["connection_geometry"]
        mask=pn["throat.groove_axial"]
        kg=c["air"]["pore.thermal_conductivity"][0]
        np.testing.assert_allclose(c["thermal"][p.THERMAL][mask],kg*40e-6*80e-6/(geom["length_i_m"][mask]+geom["length_j_m"][mask]),rtol=1e-12)
        self.assertEqual(c["property_units"][p.THERMAL],"W/K")
        for row in c["wall_rows"]:
            self.assertAlmostEqual((row["roof_allocated_volume_m3"]+row["sidewalls_allocated_volume_m3"])/row["groove_volume_m3"],1)
            self.assertLessEqual(row["roof_effective_conduction_area_m2"],row["roof_area_m2"]+1e-20)
            self.assertLessEqual(row["sidewalls_effective_conduction_area_m2"],row["sidewalls_area_m2"]+1e-20)
        self.assertAlmostEqual(sum(r["roof_area_m2"] for r in c["wall_rows"])*1e12,38400)
        self.assertAlmostEqual(sum(r["sidewalls_area_m2"] for r in c["wall_rows"])*1e12,153600)
        t=np.flatnonzero(pn["throat.gdl_groove_interface"])[0];conductance=c["thermal"][p.THERMAL][t]
        q_i=conductance*(351-350);q_j=conductance*(350-351)
        self.assertEqual(q_i+q_j,0)
        self.assertEqual(c["parameters"]["wall_status"],"ASSUMED")

    def test_F08_native_BC_masks_partial_contacts_and_source_convention(self):
        a,c=self.a,self.b;pn=c["network"];fd,h=c["vapor_algorithm"],c["thermal_algorithm"]
        self.assertEqual(len(c["full_rib_pores"]),48);self.assertEqual(len(c["partial_rib_pores"]),48)
        self.assertEqual(len(a["full_rib_pores"]),96);self.assertEqual(len(a["partial_rib_pores"]),0)
        self.assertFalse(np.isfinite(h["pore.bc.value"])[c["partial_rib_pores"]].any())
        self.assertFalse(np.isfinite(h["pore.bc.value"])[pn["pore.microgroove"]|pn["pore.channel_mouth"]].any())
        self.assertTrue(np.isfinite(fd["pore.bc.value"])[pn["pore.channel_mouth"]].all())
        self.assertEqual(np.count_nonzero(np.isfinite(fd["pore.bc.rate"])),240)
        self.assertAlmostEqual(-np.nansum(fd["pore.bc.rate"]),c["total_water_generation_mol_per_s"])
        self.assertAlmostEqual(c["CL_area_m2"],3.84e-7)
        self.assertAlmostEqual(np.nansum(h["pore.bc.rate"]),.00096)
        bottom=c["meta"]["bottom_face"][0]
        with self.assertRaises(Exception):fd.set_value_BC(pores=[bottom],values=-.1)
        with self.assertRaises(Exception):h.set_source(pores=c["full_rib_pores"][:1],propname=c["reservoir_sources"]["g2a_roof"])
        old=fd["pore.bc.value"][bottom]
        try:
            fd["pore.bc.value"][bottom]=-.1
            with self.assertRaisesRegex(ValueError,"overlap"):p.validate_algorithm(fd,c["air"])
        finally:fd["pore.bc.value"][bottom]=old

    def test_F09_safe_temperature_refresh_uniform_and_nonuniform(self):
        c=self.b;pn=c["network"];original=c["air"][p.VAPOR].copy();gdlt=c["thermal"][p.THERMAL][pn["throat.gdl"]].copy()
        p.refresh_transport_properties(c,np.full(pn.Np,360.15))
        self.assertTrue(np.all(c["air"][p.VAPOR]>original))
        np.testing.assert_array_equal(c["thermal"][p.THERMAL][pn["throat.gdl"]],gdlt)
        temp=np.linspace(340,360,pn.Np);p.refresh_transport_properties(c,temp)
        t=np.flatnonzero(pn["throat.groove_axial"])[0];i,j=pn.conns[t];g=c["connection_geometry"];k=c["air"]["pore.stagnant_film_transport_coefficient"]
        expected=g["area_vapor_m2"][t]/(g["length_i_m"][t]/k[i]+g["length_j_m"][t]/k[j])
        self.assertAlmostEqual(c["air"][p.VAPOR][t]/expected,1,places=14)
        for bad in (np.ones(2),np.full(pn.Np,float("nan")),np.zeros(pn.Np)):
            with self.assertRaisesRegex(ValueError,"temperature"):p.refresh_transport_properties(c,bad)
        params=p.assumed_test_parameters();ref=deepcopy(c["reference"]["config"]["reduced_vapor_transport"])
        try:
            c["reference"]["config"]["reduced_vapor_transport"]["channel_boundary_mode"]="engineering_robin"
            with self.assertRaisesRegex(ValueError,"PENDING_G2"):p.assemble_case(self.setup["pair"]["grooved"],c["reference"],params)
        finally:c["reference"]["config"]["reduced_vapor_transport"]=ref

    def test_F09_solver_preparation_without_assembly_or_run(self):
        self.assertFalse(self.setup["reference"]["config"]["model_choices"]["oxygen_diffusion"]["enabled"])
        self.assertFalse(self.setup["reference"]["config"]["oxygen_diagnostic"]["enabled"])
        for c in (self.a,self.b):
            for alg,phase,reservoirs in ((c["vapor_algorithm"],c["air"],None),(c["thermal_algorithm"],c["thermal"],c["reservoir_conductances"])):
                result=p.validate_algorithm(alg,phase,reservoirs=reservoirs)
                self.assertEqual(result["status"],"PASS");self.assertFalse(result["transport_matrix_assembled"])
        self.assertFalse(self.b["G2B_VAPOR_SOLVE_VALIDATED"]);self.assertFalse(self.b["quantitative_transport_ready"])
        with self.assertRaisesRegex(ValueError,"association"):
            p.validate_algorithm(self.b["vapor_algorithm"],self.a["air"])

    def test_notebook_default_off_original_cells_preserved_and_report_export(self):
        nb=json.loads((ROOT/"structured_bpp_microgroove_workflow.ipynb").read_text(encoding="utf-8"))
        digest=hashlib.sha256(json.dumps(nb["cells"][:11],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        self.assertEqual(digest,"6b9dd2eeebe3425d699fcac4014e506ac9e0af8cb4bf62184fc565ffee5a9eac")
        self.assertGreaterEqual(len(nb["cells"]),13)
        original_g2a_prefix=hashlib.sha256(json.dumps(nb["cells"][:13],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        self.assertEqual(original_g2a_prefix,"ebf223123d5472413edf93b2952e20b2de184d2ee16566ae65a4fc87a751557d")
        code="\n".join("".join(x["source"]) for x in nb["cells"] if x["cell_type"]=="code")
        compile(code,"microgroove notebook","exec");self.assertIn("RUN_G2A_SETUP = False",code)
        output=run_g2a(parameters=p.assumed_test_parameters(),pair=self.setup["pair"])
        report=output["verification"]
        self.assertEqual(report["status"],"PASS");self.assertFalse(any(report["solver_run_call_counts"].values()))
        self.assertTrue(report["G2A_OPENPNM_SETUP_READY"]);self.assertFalse(report["G2D_COUPLED_SOLVE_VALIDATED"])


if __name__=="__main__":unittest.main()
