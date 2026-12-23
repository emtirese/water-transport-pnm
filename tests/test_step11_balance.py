import math
import unittest

import numpy as np
import openpnm as op

from step9d_cases import case
from step11_cases import analytical, budget, four_identity, native
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_liquid_ownership import remap_prescribed_contact


class Balance(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for key in set(op.Workspace()) - self.projects:
            op.Workspace().close_project(op.Workspace()[key])

    def test_four_identity_oracle_and_conversions(self):
        inputs = four_identity()
        result = budget(inputs)
        expected = {("physical_owner",42):(10,6,4), ("physical_owner",13):(3,7,-4),
                    ("physical_owner",77):(5,5,0), ("independent_nucleus",0):(2,0,2)}
        self.assertEqual(len(result["records"]),4)
        for row in result["records"]:
            key = row["identity_kind"], row["identity_id"]
            np.testing.assert_allclose([row[k]*1e12 for k in ("condensation_mol_per_s","evaporation_mol_per_s","net_mol_per_s")],
                                       expected[key],atol=1e-14)
            self.assertEqual(row["net_kg_per_s"], row["net_mol_per_s"]*result["water_molar_mass_kg_per_mol"])
            self.assertAlmostEqual(row["net_m3_per_s"], row["net_kg_per_s"]/997, places=30)
        self.assertAlmostEqual(result["domain"]["net_mol_per_s"]*1e12,2)
        self.assertEqual(result["coverage"]["included"],10)
        self.assertIsNone(result["vapor_balance"])
        self.assertEqual(result["records"],budget(inputs)["records"])

    def test_native_mixed_owner_sign_balance_independent_edges(self):
        for inputs in (native(-.3), native(-.1), native(-.1,two_owners=True)):
            result = budget(inputs)
            pn = inputs["network"]
            x = inputs["vapor"][mb.X]
            g = inputs["vapor"][mb.G]
            rates = {i: [] for i in range(pn.Np)}
            for t,(a,b) in enumerate(pn.conns):
                edge = g[t]*(x[a]-x[b])
                rates[a].append(edge)
                rates[b].append(-edge)
            outlet = math.fsum(math.fsum(rates[p]) for p in inputs["boundary"]["channel_pores"])
            net = math.fsum(math.fsum(rates[p]) for row in result["records"] for p in row["interface_ids"])
            self.assertAlmostEqual(outlet+net,0,places=14)
            for row in result["records"]:
                self.assertAlmostEqual(row["net_mol_per_s"],math.fsum(math.fsum(rates[p]) for p in row["interface_ids"]))
        mixed = budget(native(-.1,two_owners=True))
        self.assertEqual(len(mixed["records"]),2)
        self.assertGreater(mixed["domain"]["condensation_mol_per_s"],0)
        self.assertGreater(mixed["domain"]["evaporation_mol_per_s"],0)

    def test_empty_zero_owner_and_retained_small_net(self):
        pn,cap,state = case()
        self.assertEqual(budget(analytical(pn,cap,state,np.zeros(6)))["records"],[])
        pn,cap,state = case(partial={0:1e-14})
        result = budget(analytical(pn,cap,state,np.zeros(6),g=np.zeros(5)))
        self.assertEqual(result["records"][0]["exchange_status"],"no_accessible_interface")
        self.assertGreater(result["records"][0]["liquid_m3"],0)
        pn,cap,state = case(full=[0,2],throat_full=[1],attach=[(1,0,2,True)],owners={2:10},active=[0,2])
        result = budget(analytical(pn,cap,state,[1,0,-1+1e-13,0,0,0]))
        self.assertEqual(result["records"][0]["tendency"],"numerically_balanced")
        self.assertGreater(result["records"][0]["net_mol_per_s"],0)

    def test_contact_remap_reuses_owner_and_keeps_raw_volumes(self):
        pn,cap,state = case(full=[0],partial={2:.5},throat_full=[1],attach=[(1,0,2,False)],active=[0,2])
        contacts = state["throat.endpoint_contact"].copy()
        contacts[1] = True
        joined = remap_prescribed_contact(pn,state,cap,contacts)
        for element in ("pore","throat"):
            np.testing.assert_array_equal(joined[element+".liquid_volume"],state[element+".liquid_volume"])
        result = budget(analytical(pn,cap,joined,[1,0,-1,0,0,0]))
        self.assertEqual(result["records"][0]["interface_ids"],[0,2])
        self.assertEqual(result["records"][0]["identity_id"],10)
        self.assertEqual(result["records"][0]["net_mol_per_s"],0)
        self.assertEqual(joined["lineage"]["10"],[10,12])

