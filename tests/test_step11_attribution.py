import copy
import unittest

import numpy as np
import openpnm as op

from step9d_cases import case
from step11_cases import analytical, native
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_liquid_ownership import state_revision


class Attribution(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for key in set(op.Workspace()) - self.projects:
            op.Workspace().close_project(op.Workspace()[key])

    def test_native_supplied_empty_both_signs_and_inaccessible(self):
        for xc, inaccessible, expected in ((-.3, False, .1), (-.1, False, -.1), (-.1, True, 0)):
            inputs = native(xc, inaccessible=inaccessible)
            members = list(map(id, inputs["network"].project))
            result = mb.attribute_interface_rates(**inputs)
            self.assertEqual(result["identity_id"][2], 10)
            self.assertTrue(result["supplied_empty"][2])
            self.assertAlmostEqual(result["q"][2], expected)
            self.assertEqual(result["active"][2], not inaccessible)
            self.assertEqual(members, list(map(id, inputs["network"].project)))

    def test_namespaces_prospective_released_and_tiny(self):
        pn, cap, state = case(partial={0:1e-14}, owners={0:1}, active=[0,2,3])
        state["pore.prospective_nucleus_id"][3] = 2
        state["revision"] = state_revision(pn, state)
        inputs = analytical(pn, cap, state, [2,0,3,4,0,0])
        result = mb.attribute_interface_rates(**inputs)
        self.assertEqual(result["identity_id"][[0,2,3]].tolist(), [1,1,2])
        self.assertEqual(result["identity_kind"][[0,2,3]].tolist(),
                         ["physical_owner","independent_nucleus","independent_nucleus"])
        self.assertGreater(state["pore.liquid_volume"][0], 0)
        dry = mb.attribute_interface_rates(**native(-.1, empty=True))
        self.assertFalse(dry["active"].any())
        self.assertFalse(dry["q"].any())

    def test_ambiguous_isolated_unresolved_preserve_inventory(self):
        for kwargs in (dict(full=[0,5], throat_full=[1,4], attach=[(1,0,2,False),(4,5,2,False)]),
                       dict(throat_partial={1:.4}, isolated=[1]),
                       dict(throat_partial={1:.4}, allow_unresolved=True)):
            pn, cap, state = case(**kwargs)
            with self.assertRaises(mb.AttributionError) as caught:
                mb.attribute_interface_rates(**analytical(pn, cap, state, np.zeros(pn.Np)))
            self.assertGreater(caught.exception.inventory["total_liquid_volume_m3"], 0)

    def test_adjacent_current_nuclei_are_independent(self):
        pn, cap, state = case(active=[0,2])
        attr = mb.attribute_interface_rates(**analytical(pn,cap,state,[3,0,1,0,0,0]))
        self.assertIn([0,2],pn.conns.tolist())
        self.assertEqual(attr["identity_id"][[0,2]].tolist(),[0,1])
        self.assertEqual(attr["identity_kind"][[0,2]].tolist(),["independent_nucleus"]*2)

    def test_reject_stale_forged_and_inadmissible(self):
        inputs = native(-.1)
        for key, value in (("temperature_k", 351), ("pressure_pa", 90000)):
            mutated = {**inputs, "provenance":{**inputs["provenance"], key:value}}
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                mb.attribute_interface_rates(**mutated)
        mutated = {**inputs, "boundary":{**inputs["boundary"], "channel_log_xb":-.15}}
        with self.assertRaises(ValueError):
            mb.attribute_interface_rates(**mutated)
        switched = copy.deepcopy(inputs["vapor"])
        switched[mb.ACTIVE][2] = False
        with self.assertRaises(ValueError):
            mb.attribute_interface_rates(**{**inputs,"vapor":switched})
        switched = copy.deepcopy(inputs["vapor"])
        switched[mb.RATE][[0,2]] = switched[mb.RATE][[2,0]]
        with self.assertRaises(ValueError):
            mb.attribute_interface_rates(**{**inputs,"vapor":switched})
        inputs["network"]["pore.coords"][0,0] += 1
        with self.assertRaises(ValueError):
            mb.attribute_interface_rates(**inputs)
        pn, cap, state = case(active=[0])
        for rates in ([0,1,0,0,0,0], [-1,0,0,0,0,0], [1,2], [np.nan,0,0,0,0,0]):
            with self.assertRaises(ValueError):
                mb.attribute_interface_rates(**analytical(pn, cap, state, rates))
        forged = copy.deepcopy(state)
        forged["pore.prospective_nucleus_id"][0] = 22
        forged["revision"] = state_revision(pn, forged)
        with self.assertRaisesRegex(ValueError, "Forged"):
            mb.attribute_interface_rates(**analytical(pn, cap, forged, [1,0,0,0,0,0]))

