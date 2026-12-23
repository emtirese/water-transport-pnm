"""Graph and native Level A retraction acceptance."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import openpnm as op

from step10_cases import SETTINGS,model,native,rates
from test_step10a_retraction import Cases
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10 import continue_retraction_once,load_retraction_checkpoint
from openpnm_project.steps.reduced_retraction import reconstruct_retraction,withdraw_scratch
from openpnm_project.steps.reduced_cluster_mass_balance import WATER_MOLAR_MASS_KG_PER_MOL
from openpnm_project.steps.reduced_pending_events import make_pending_event
from openpnm_project.steps.reduced_growth_continuation import _reserve


class Topology(Cases):
    def test_native_bridge_split_refresh_and_restart(self):
        inputs,root,settings = native()
        original = d._digest(root)
        result = continue_retraction_once(inputs,root,drainage=settings)
        self.assertEqual(result["status"],"accepted",str(result.get("evidence")))
        child = result["checkpoint"]
        trace = child["transition"]
        self.assertEqual(d._digest(root),original)
        self.assertEqual([x["owner_id"] for x in trace["lineage"][0]["children"]],[10,11])
        self.assertEqual(trace["lost_contacts"],[{"throat":2,"pore":1},{"throat":2,"pore":2}])
        self.assertEqual([r["identity_id"] for r in child["rate"]["budget"]["records"]],[10,11])
        self.assertTrue(all(r["net_mol_per_s"]<0 for r in child["rate"]["budget"]["records"]))
        self.assertLess(trace["ledger"][0]["q_mol_per_s"],0.)
        np.testing.assert_array_equal(child["state"]["pore.liquid_volume"],root["state"]["pore.liquid_volume"])
        self.assertEqual(child["state"]["throat.liquid_volume"][2],0.)
        self.assertEqual(child["state"]["throat.liquid_volume"][3],root["state"]["throat.liquid_volume"][3])
        self.assertEqual(child["pending"][0]["owner_id"],11)
        self.assertNotEqual(child["pending"][0]["revision"],root["pending"][0]["revision"])
        with tempfile.TemporaryDirectory() as work:
            path=d.save_checkpoint(Path(work)/"retraction.json",child)
            with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
                reloaded=load_retraction_checkpoint(path,inputs,root)
                self.assertEqual(d._digest(child),d._digest(reloaded))
                with self.assertRaisesRegex(ValueError,"parent or sequence"):
                    load_retraction_checkpoint(path,inputs,root,parent=reloaded)
            replay=continue_retraction_once(inputs,reloaded,drainage=settings)
            self.assertEqual(replay["status"],"accepted",str(replay.get("evidence")))
            self.assertNotIn(2,[row["index"] for row in replay["checkpoint"]["transition"]["ledger"]
                                if row["element"]=="throat"])

    def test_loop_stays_joined_and_retains_partial_throat(self):
        inputs,root,settings = native(loop=True)
        result=continue_retraction_once(inputs,root,drainage=settings)
        self.assertEqual(result["status"],"accepted",str(result.get("evidence")))
        child=result["checkpoint"]
        self.assertEqual(child["state"]["physical_cluster_count"],1)
        self.assertEqual(child["transition"]["lineage"][0]["status"],"retained")
        self.assertEqual(len(child["transition"]["lost_contacts"]),2)
        self.assertEqual(child["state"]["throat.liquid_volume"][3],root["state"]["throat.liquid_volume"][3])

    def test_complete_depletion_cancels_claim_and_retires_owner(self):
        pn,cap,state,ch=model([[0,1]],partial={1:.3},active=[1])
        pending=_reserve(pn,state,cap,[make_pending_event(pn,state,cap,{"target_pore_id":1},event_id="body")])
        scratch=withdraw_scratch(**rates(pn,cap,state,ch,[0,-1e-9]),drainage=SETTINGS)
        child,claims,cancelled,topology=reconstruct_retraction(pn,cap,state,pending,scratch)
        self.assertEqual(child["physical_cluster_count"],0)
        self.assertEqual(child["owner_id_high_watermark"],11)
        self.assertEqual(topology["lineage"][0]["status"],"depleted")
        self.assertFalse(claims)
        self.assertEqual(cancelled[0]["reason"],"physical_claim_anchor_depleted")

    def test_partial_throat_withdrawal_retains_source_contact(self):
        pn,cap,state,ch=model([[1,2],[0,1],[0,2],[0,3]],pressures=[1000,5000,6000,7000],
                full=[2],partial={3:.2},throats={0:(2,1,.6,False)},active=[2,3])
        m3_per_mol=WATER_MOLAR_MASS_KG_PER_MOL/997.
        scratch=withdraw_scratch(**rates(pn,cap,state,ch,[0,0,-.2e-16/m3_per_mol,-.2e-15/m3_per_mol]),
                                 drainage=SETTINGS)
        child,_,_,topology=reconstruct_retraction(pn,cap,state,[],scratch)
        self.assertAlmostEqual(child["throat.liquid_volume"][0]*1e16,.4)
        np.testing.assert_array_equal(child["throat.endpoint_contact"],state["throat.endpoint_contact"])
        self.assertFalse(topology["lost_contacts"])

    def test_unsupported_ambiguous_split_rolls_back(self):
        inputs,root,_=native(loop=True)
        # Withdraw the only partially filled pore body. Both retained full
        # throats then touch the same empty node from opposite split owners.
        old = root["state"]
        pn,cap=inputs["network"],inputs["capillary"]
        # Remove the alternative bridge between the two full source pores,
        # retaining two separately anchored full throats to pore 2.
        from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state
        tv=old["throat.liquid_volume"].copy()
        tv[5]=0
        args={k:old[name].copy() for k,name in {
              "throat_owner":"throat.liquid_owner_id","source_pore":"throat.invasion_source_pore",
              "target_pore":"throat.invasion_target_pore","endpoint_contact":"throat.endpoint_contact"}.items()}
        for name,value in args.items():
            value[5]=False if name=="endpoint_contact" else -1
        root["state"]=build_evolution_state(pn,{**old,"throat.liquid_volume":tv},cap,
            pore_owner=old["pore.liquid_owner_id"],active_equilibrium_mask=old[d.mb.ACTIVE],**args)
        root["pending"]=[]
        before=d._digest(root)
        result=continue_retraction_once(inputs,root,drainage=SETTINGS)
        self.assertEqual(result["status"],"blocked")
        self.assertEqual(result["reason"],"level_a_refresh_unsupported")
        self.assertIn("ambiguous",result["evidence"]["message"])
        self.assertEqual(d._digest(root),before)
        self.assertEqual(result["parent_digest"],before)

