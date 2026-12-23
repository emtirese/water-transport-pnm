import copy,math,unittest
import numpy as np
import openpnm as op
from step9e_cases import integrated_cases,competition_cases
from step9d_cases import case,outward
from openpnm_project.steps.reduced_liquid_ownership import validate_evolution_state,inventory_audit
from openpnm_project.steps.reduced_pending_events import pending_to_json,pending_from_json


def independent_components(pn,s):
    # Independent Python traversal, not SciPy labels or the production helper.
    positive={('p',i) for i,v in enumerate(s['pore.liquid_volume']) if v>0}
    positive|={('t',i) for i,v in enumerate(s['throat.liquid_volume']) if v>0}
    adjacency={k:set() for k in positive}
    for t,(i,j) in enumerate(pn.conns):
        for endpoint,p in enumerate((i,j)):
            if s['throat.endpoint_contact'][t,endpoint]:
                adjacency[('p',int(p))].add(('t',t));adjacency[('t',t)].add(('p',int(p)))
    groups=[];unseen=set(positive)
    while unseen:
        stack=[min(unseen)];group=set()
        while stack:
            node=stack.pop()
            if node in group:continue
            group.add(node);stack.extend(adjacency[node]-group)
        unseen-=group;groups.append(group)
    return groups


class TestIndependentArchitectureAudit(unittest.TestCase):
    def setUp(self):self.projects=set(op.Workspace().keys())
    def tearDown(self):
        for key in set(op.Workspace().keys())-self.projects:op.Workspace().close_project(op.Workspace()[key])

    def test_deficits_against_independent_numbers_and_graph_traversal(self):
        cases=integrated_cases()
        try:
            for record in cases:
                pn,s=record['network'],record['state'];before=copy.deepcopy(s)
                if record['expected_deficit_m3'] is not None:
                    np.testing.assert_allclose(record['event']['total_event_deficit_m3'],record['expected_deficit_m3'],rtol=1e-13,atol=0)
                groups=independent_components(pn,s)
                owners=[]
                for group in groups:
                    ids={int(s[('pore' if kind=='p' else 'throat')+'.liquid_owner_id'][i]) for kind,i in group}
                    self.assertEqual(len(ids),1);owners.extend(ids)
                self.assertEqual(len(owners),len(set(owners)));self.assertEqual(len(groups),s['physical_cluster_count'])
                raw=math.fsum([float(v) for v in s['pore.liquid_volume']]+[float(v) for v in s['throat.liquid_volume']])
                self.assertEqual(raw,inventory_audit(s)['total_liquid_volume_m3'])
                validate_evolution_state(pn,s,record['capillary'])
                for k,v in before.items():
                    if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,s[k])
        finally:
            for r in cases:op.Workspace().close_project(r['network'].project)

    def test_claim_capacity_independent_sum_and_prescribed_contact_conservation(self):
        cases=competition_cases()
        try:
            for r in cases:
                s=r['state'];ledger=r['reservation']['claims'];keys=[(c['kind'],c['id']) for c in ledger]
                self.assertEqual(len(keys),len(set(keys)))
                planned=0.
                for kind,i in keys:
                    element='pore' if kind=='pore' else 'throat'
                    planned+=float(s[element+'.liquid_capacity'][i]-s[element+'.liquid_volume'][i])
                self.assertGreaterEqual(planned,0)
                reloaded=pending_from_json(pending_to_json(r['reservation']['events']),r['network'],s,r['capillary'])
                self.assertEqual(reloaded,r['reservation']['events'])
            shared=cases[1]
            self.assertEqual(sum(c['kind']=='pore' and c['id']==2 for c in shared['reservation']['claims']),1)
            before,after=cases[3]['before_state'],cases[3]['state']
            for key in ('pore.liquid_volume','throat.liquid_volume'):np.testing.assert_array_equal(before[key],after[key])
            np.testing.assert_allclose(math.fsum(before['pore.liquid_volume'])+math.fsum(before['throat.liquid_volume']),1.6e-15,rtol=1e-13,atol=0)
            self.assertEqual(set(after['lineage']['10']),{10,12})
        finally:
            for r in cases:op.Workspace().close_project(r['network'].project)

    def test_state_and_contact_revision_tampering_is_rejected(self):
        pn,cap,s=case(full=[0],throat_partial={1:.4},attach=[(1,0,2,False)])
        bad=copy.deepcopy(s);bad['throat.endpoint_contact'][1,:]=False
        with self.assertRaises(ValueError):validate_evolution_state(pn,bad,cap)
        bad=copy.deepcopy(s);bad['pore.liquid_owner_id'][0]=99
        with self.assertRaises(ValueError):validate_evolution_state(pn,bad,cap)

    def test_serialized_post_contact_deficit_and_claim_identity_cannot_be_forged(self):
        from openpnm_project.steps.reduced_pending_events import make_pending_event,reserve_pending_events
        import json
        pn,cap,s=case(full=[0],partial={2:.5},throat_partial={1:.4},attach=[(1,0,2,False)])
        event=make_pending_event(pn,s,cap,outward(),event_id='join')
        event=reserve_pending_events(pn,s,cap,[event])['events'][0]
        for field in ('post_contact_body_deficit_m3','owner_kind'):
            data=json.loads(pending_to_json([event]))
            if field=='owner_kind':data['events'][0]['claims'][0]['owner_kind']='nucleus'
            else:data['events'][0][field]=0
            with self.assertRaises(ValueError):pending_from_json(json.dumps(data),pn,s,cap)


if __name__=='__main__':unittest.main()
