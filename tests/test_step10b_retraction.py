"""Signed interval arithmetic against independent controlled SI oracles."""
import math

from step10_cases import SETTINGS,model,rates
from test_step10a_retraction import Cases
from openpnm_project.diagnostics.reduced_step12c import _digest
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked
from openpnm_project.steps.reduced_retraction import select_retraction,withdraw_scratch


class Withdrawal(Cases):
    def test_terminal_and_partial_owner_same_clock(self):
        pn,cap,state,ch = model([[0,1],[0,2]],partial={1:.2,2:.75},active=[1,2])
        conv = mb.WATER_MOLAR_MASS_KG_PER_MOL/997.
        inputs = rates(pn,cap,state,ch,[0,-.2e-15/conv,-.25e-15/conv])
        before=_digest(state)
        result=withdraw_scratch(**inputs,drainage=SETTINGS)
        self.assertAlmostEqual(result["after_s"],1.)
        self.assertEqual(result["inventories"]["pore"][1],0.)
        self.assertAlmostEqual(result["inventories"]["pore"][2]*1e15,.5)
        self.assertAlmostEqual(result["conservation"]["actual_signed_storage_m3"]*1e15,-.45)
        self.assertLessEqual(abs(result["conservation"]["storage_residual_m3"]),result["conservation"]["storage_bound_m3"])
        self.assertEqual(_digest(state),before)

    def test_zero_mixed_and_missing_displacement(self):
        pn,cap,state,ch = model([[0,1],[0,2]],partial={1:.5,2:.5},active=[1,2])
        for q,reason in [([0,0,0],"no_signed_retraction_rate"),([0,-1e-8,1e-8],"requires_step10d")]:
            with self.assertRaisesRegex(GrowthBlocked,reason):
                withdraw_scratch(**rates(pn,cap,state,ch,q),drainage=SETTINGS)
        with self.assertRaisesRegex(GrowthBlocked,"no_admissible_retreat"):
            withdraw_scratch(**rates(pn,cap,state,ch,[0,0,-1e-8]))

    def test_positive_tiny_inventory_and_clock_resolution(self):
        fraction=math.ulp(1.)
        pn,cap,state,ch = model([[0,1]],partial={1:fraction},active=[1])
        inp=rates(pn,cap,state,ch,[0,-1e-9])
        rec=withdraw_scratch(**inp,drainage=SETTINGS)
        self.assertGreater(rec["ledger"][0]["stored_withdrawal_m3"],0.)
        self.assertEqual(rec["inventories"]["pore"][1],0.)
        state["elapsed_time_s"]=1.
        with self.assertRaisesRegex(GrowthBlocked,"below_elapsed_time_resolution"):
            withdraw_scratch(**inp,drainage=SETTINGS)

    def test_stale_candidate_and_rate_binding(self):
        pn,cap,state,ch = model([[0,1]],partial={1:.5},active=[1])
        inp=rates(pn,cap,state,ch,[0,-1e-9])
        row=select_retraction(**inp,drainage=SETTINGS)["selected"][0]
        with self.assertRaisesRegex(GrowthBlocked,"stale_or_ineligible"):
            withdraw_scratch(**inp,drainage=SETTINGS,proposal={**row,"revision":"stale"})
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            withdraw_scratch(**{**inp,"fingerprint":"stale"},drainage=SETTINGS)

