"""Read-only gas reachability, threshold and stale attribution checks."""
import unittest

import openpnm as op

from step10_cases import SETTINGS,model,rates
from openpnm_project.diagnostics.reduced_step12c import _digest
from openpnm_project.steps.reduced_retraction import Drainage,select_retraction


class Cases(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for p in set(op.Workspace())-self.projects:
            op.Workspace().close_project(op.Workspace()[p])


class Candidate(Cases):
    def test_dry_access_order_and_unchanged_inventory(self):
        pn,cap,state,channel = model([[0,1],[1,2],[0,2],[2,3]],pressures=[9000,5000,3500,1000],
                                      partial={2:.5},active=[2])
        args = rates(pn,cap,state,channel,[0,0,-1e-9,0])
        before = _digest(state)
        result = select_retraction(**args,drainage=SETTINGS)
        row = result["selected"][0]
        self.assertEqual((row["index"],row["entry_throat"],row["gas_path_pores"]),(2,2,[0,2]))
        self.assertAlmostEqual(row["threshold_pa"],3500.)
        self.assertAlmostEqual(row["inventory_m3"],.5e-15)
        self.assertEqual(_digest(state),before)
        self.assertEqual(select_retraction(**args)["selected"],[])
        small = Drainage(60.,100.)
        self.assertEqual(select_retraction(**args,drainage=small)["selected"],[])

    def test_trapped_vapor_access_does_not_authorize_displacement(self):
        # Gas may diffuse between 2 and 3, but there is no all-dry path from
        # channel 0 through the intervening liquid in pore 1.
        pn,cap,state,channel = model([[0,1],[1,2],[2,3]],partial={1:.4,3:.5},active=[1,3])
        args = rates(pn,cap,state,channel,[0,0,0,-1e-9])
        res = select_retraction(**args,drainage=SETTINGS)
        self.assertEqual(res["selected"],[])
        self.assertEqual(res["candidates"][0]["reason"],"no_channel_connected_dry_access")

    def test_partial_throat_gas_side_independent_of_endpoint_order(self):
        for source,target in [(2,1),(1,2)]:
            pn,cap,state,channel = model([[1,2],[0,target],[0,source]],pressures=[1000,4000,5000],
                full=[source],throats={0:(source,target,.45,False)},active=[source])
            q=[0.,0.,0.]
            q[source]=-1e-9
            opts=select_retraction(**rates(pn,cap,state,channel,q),drainage=SETTINGS)
            self.assertEqual(opts["selected"][0]["element"],"throat")
            self.assertEqual(opts["selected"][0]["gas_path_pores"],[0,target])
            self.assertEqual(opts["selected"][0]["endpoint_contact"],[source==1,source==2])

    def test_stale_rate_snapshot_rejected_before_selection(self):
        pn,cap,state,channel = model([[0,1]],partial={1:.5},active=[1])
        args = rates(pn,cap,state,channel,[0,-1e-9])
        args["fingerprint"]="not-current"
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            select_retraction(**args,drainage=SETTINGS)

