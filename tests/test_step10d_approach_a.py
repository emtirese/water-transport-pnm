"""Step 10d Gate 1. Independent Washburn priorities without pressure gating."""
from dataclasses import replace
import math

from step10_cases import SETTINGS,model,rates
from test_step10a_retraction import Cases
from openpnm_project.steps.reduced_cluster_mass_balance import WATER_MOLAR_MASS_KG_PER_MOL
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked
from openpnm_project.steps.reduced_retraction import Drainage,select_retraction,withdraw_scratch


APPROACH_A = Drainage(water_receding_angle_deg=60.,mode="capillary_priority")


class CapillaryPriority(Cases):
    def test_order_tie_and_inaccessible_adjacency(self):
        pn,cap,state,ch = model([[0,1],[0,2],[1,3],[2,3],[3,4]],
                pressures=[8500,8500,4000,4000,1000],partial={3:.5,4:.5},active=[3,4])
        args = rates(pn,cap,state,ch,[0,0,0,-1e-8,0])
        outcome=select_retraction(**args,drainage=APPROACH_A)
        rows=[r for r in outcome["candidates"] if r["reason"]=="admissible"]
        self.assertEqual(len(rows),2)
        for row in rows:
            radius=float(pn["throat.diameter"][row["entry_throat"]])/2
            expected=-2*.063*math.cos(math.radians(120))/radius
            self.assertAlmostEqual(row["threshold_pa"],expected)
            self.assertIsNone(row["applied_gas_over_liquid_pressure_pa"])
        self.assertEqual(outcome["selected"][0]["entry_throat"],2)
        self.assertNotIn(4,[row["entry_throat"] for row in rows])
        self.assertIsNone(outcome["displacement_pressure_pa"])
        # The adjacent liquid pair alone gives neither owner a fresh gas path.
        trapped=rates(pn,cap,state,ch,[0,0,0,0,-1e-8])
        self.assertFalse(select_retraction(**trapped,drainage=APPROACH_A)["selected"])
        with self.assertRaisesRegex(GrowthBlocked,"no_admissible_retreat"):
            withdraw_scratch(**trapped,drainage=APPROACH_A)

    def test_lower_threshold_determines_location_and_rate_determines_time(self):
        pn,cap,state,ch = model([[0,1],[1,2],[0,2]],pressures=[9000,5000,3500],partial={2:.5},active=[2])
        conv=WATER_MOLAR_MASS_KG_PER_MOL/997.
        args=rates(pn,cap,state,ch,[0,0,-.25e-15/conv])
        row=select_retraction(**args,drainage=APPROACH_A)["selected"][0]
        self.assertEqual(row["entry_throat"],2)
        self.assertEqual(row["gas_path_pores"],[0,2])
        self.assertAlmostEqual(row["threshold_pa"],3500.)
        event=withdraw_scratch(**args,drainage=APPROACH_A)
        self.assertAlmostEqual(event["interval_s"],2.)
        self.assertEqual(event["ledger"][0]["stored_withdrawal_m3"],.5e-15)
        self.assertFalse(select_retraction(**args,drainage=replace(APPROACH_A,water_receding_angle_deg=None))["selected"])

    def test_explicit_pressure_gate_remains_separate(self):
        pn,cap,state,ch=model([[0,1]],pressures=[3500],partial={1:.5},active=[1])
        args=rates(pn,cap,state,ch,[0,-1e-8])
        row=select_retraction(**args,drainage=SETTINGS)["selected"][0]
        self.assertEqual(row["applied_gas_over_liquid_pressure_pa"],20000.)
        self.assertFalse(select_retraction(**args,drainage=Drainage(60.,100.))["selected"])
        self.assertTrue(select_retraction(**args,drainage=APPROACH_A)["selected"])
        with self.assertRaisesRegex(ValueError,"takes no displacement pressure"):
            select_retraction(**args,drainage=replace(APPROACH_A,gas_over_liquid_pressure_pa=20000.))

