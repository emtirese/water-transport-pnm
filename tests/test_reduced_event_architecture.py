import copy,json,unittest
import numpy as np
import openpnm as op
from step9d_cases import case,outward
from step9c_verification_cases import snapshot,fixture
from openpnm_project.steps.reduced_liquid_ownership import (build_evolution_state,validate_evolution_state,inventory_audit,
    remap_prescribed_contact,interface_ownership)
from openpnm_project.steps.reduced_event_volume import evaluate_event,self_filling_events
from openpnm_project.steps.reduced_pending_events import (make_pending_event,refresh_pending,transition_pending,
    reserve_pending_events,pending_to_json,pending_from_json,remap_pending_after_prescribed_contact,continuation_order)
from openpnm_project.steps.reduced_invasion_candidates import select_reduced_invasion_candidates
from openpnm_project.steps.reduced_physical_vapor import solve_physical_vapor_diagnostic


class DisposableProjects(unittest.TestCase):
    def setUp(self):self.projects=set(op.Workspace().keys())
    def tearDown(self):
        for key in set(op.Workspace().keys())-self.projects:op.Workspace().close_project(op.Workspace()[key])


class TestInventoryContacts(DisposableProjects):
    def test_zero_and_active_empty_self_fill_no_outward(self):
        pn,cap,s=case(active=[0]);events=self_filling_events(pn,s,cap)
        self.assertEqual(len(events),1);self.assertEqual(events[0]['owner_kind'],'nucleus')
        np.testing.assert_allclose(events[0]['total_event_deficit_m3'],1e-15,rtol=1e-13,atol=0)
        self.assertEqual(select_reduced_invasion_candidates(pn,s,cap)['selected_candidate_count'],0)
        self.assertEqual(s['physical_cluster_count'],0);self.assertEqual(inventory_audit(s)['total_liquid_volume_m3'],0)

    def test_released_historical_zero_site_not_self_fill(self):
        pn,cap,s=case();self.assertEqual(self_filling_events(pn,s,cap),[])

    def test_partial_body_raw_inventory_and_deficit(self):
        pn,cap,s=case(partial={0:.4});e=self_filling_events(pn,s,cap)[0]
        np.testing.assert_allclose(e['total_event_deficit_m3'],.6e-15,rtol=1e-13,atol=0)
        self.assertEqual(e['owner_id'],10);self.assertEqual(select_reduced_invasion_candidates(pn,s,cap)['selected_candidate_count'],0)

    def test_new_invasion_staged_deficit(self):
        pn,cap,s=case(full=[0]);e=evaluate_event(pn,s,cap,outward())
        np.testing.assert_allclose([e['throat_deficit_m3'],e['pore_deficit_m3'],e['total_event_deficit_m3']],[.1e-15,1e-15,1.1e-15],rtol=1e-13,atol=0)
        self.assertTrue(e['throat_completion_requires_rate_revalidation'])

    def test_partial_attached_throat_resumes_same_owner(self):
        pn,cap,s=case(full=[0],throat_partial={1:.4},attach=[(1,0,2,False)])
        e=evaluate_event(pn,s,cap,outward())
        np.testing.assert_allclose([s['throat.liquid_volume'][1],e['throat_deficit_m3'],e['total_event_deficit_m3']],[.04e-15,.06e-15,1.06e-15],rtol=1e-13,atol=0)
        self.assertEqual(s['throat.physical_cluster_id'][1],10);self.assertEqual(s['physical_cluster_count'],1)
        r=select_reduced_invasion_candidates(pn,s,cap);self.assertFalse(r['records'][0]['candidate_available']);self.assertTrue(r['records'][0]['continuation_available'])

    def test_full_front_empty_target_no_physical_pore_created(self):
        pn,cap,s=case(full=[0],throat_full=[1],attach=[(1,0,2,False)])
        e=evaluate_event(pn,s,cap,outward())
        self.assertEqual(e['throat_deficit_m3'],0);self.assertEqual(e['total_event_deficit_m3'],1e-15)
        self.assertEqual(s['pore.liquid_owner_id'][2],-1);self.assertEqual(s['pore.liquid_volume'][2],0)

    def test_independent_target_connection_and_post_contact_body(self):
        for fraction in (0.,.4):
            kw={'throat_partial':{1:fraction},'attach':[(1,0,2,False)]} if fraction else {}
            pn,cap,s=case(full=[0],partial={2:.5},**kw);e=evaluate_event(pn,s,cap,outward())
            self.assertEqual(e['event_type'],'cluster_connection')
            np.testing.assert_allclose(e['total_event_deficit_m3'],(.1-.1*fraction)*1e-15,rtol=1e-13,atol=0)
            self.assertEqual(e['post_contact_body_deficit_m3'],.5e-15)
            self.assertEqual(s['physical_cluster_count'],2)

    def test_prescribed_contact_remap_conserves_every_raw_element(self):
        pn,cap,s=case(full=[0],partial={2:.5},throat_full=[1],attach=[(1,0,2,False)])
        before=copy.deepcopy(s);contacts=s['throat.endpoint_contact'].copy();contacts[1]=True
        joined=remap_prescribed_contact(pn,s,cap,contacts)
        self.assertEqual(joined['physical_cluster_count'],1);self.assertEqual(joined['pore.liquid_owner_id'][2],10)
        self.assertEqual(joined['lineage']['10'],[10,12])
        for k in ('pore.liquid_volume','throat.liquid_volume','pore.nucleus_id'):np.testing.assert_array_equal(joined[k],s[k])
        self.assertEqual(inventory_audit(joined)['total_liquid_volume_m3'],inventory_audit(before)['total_liquid_volume_m3'])
        self.assertEqual(evaluate_event(pn,joined,cap,outward())['total_event_deficit_m3'],.5e-15)

    def test_isolated_and_ambiguous_legacy_inventory_kept(self):
        pn,cap,s=case(throat_partial={1:.4},isolated=[1])
        a=inventory_audit(s);self.assertEqual(a['assigned_liquid_volume_m3'],.04e-15);self.assertEqual(a['unresolved_liquid_volume_m3'],0)
        self.assertFalse(interface_ownership(pn,s,cap,np.ones(pn.Nt))['executable'])
        old=snapshot(pn,throat_partial={1:.4})
        with self.assertRaises(ValueError):build_evolution_state(pn,old,cap)
        unresolved=build_evolution_state(pn,old,cap,allow_unresolved=True)
        self.assertEqual(unresolved['inventory_audit']['unresolved_liquid_volume_m3'],.04e-15)

    def test_tiny_positive_volume_assigned_or_unresolved_never_erased(self):
        pn,cap,s=case(partial={0:1e-14});self.assertFalse(s['pore.inventory_active'][0])
        self.assertEqual(s['pore.liquid_owner_id'][0],10)
        self.assertEqual(inventory_audit(s)['total_liquid_volume_m3'],s['pore.liquid_volume'][0])
        self.assertTrue(inventory_audit(s)['exact_once_coverage'])

    def test_invalid_contact_partial_two_sided_and_owner_split(self):
        with self.assertRaises(ValueError):case(full=[0,2],throat_partial={1:.4},attach=[(1,0,2,True)],owners={0:10,2:10})
        with self.assertRaisesRegex(ValueError,'split'):case(full=[0,2],owners={0:77,2:77})
        pn,cap,s=case(full=[0]);bad=copy.deepcopy(s);bad['pore.liquid_volume'][0]*=2
        with self.assertRaises(ValueError):validate_evolution_state(pn,bad,cap)
        with self.assertRaises(ValueError):evaluate_event(pn,s,cap,{'source_pore_id':-1,'target_pore_id':2,'candidate_throat_id':1})

    def test_heterogeneous_capacity_and_pure_read_repeat(self):
        pn,cap,s=case(partial={0:.4});old=copy.deepcopy(s)
        # A separately prescribed heterogeneous body, no state mutation.
        static=snapshot(pn,partial={0:.4});static['pore.liquid_capacity'][0]=2e-15
        hetero=build_evolution_state(pn,static,cap,pore_owner=s['pore.liquid_owner_id'],endpoint_contact=np.zeros((pn.Nt,2),bool))
        e=evaluate_event(pn,hetero,cap,{'target_pore_id':0,'candidate_throat_id':None})
        np.testing.assert_allclose(e['total_event_deficit_m3'],1.6e-15,rtol=1e-13,atol=0)
        for _ in range(2):validate_evolution_state(pn,s,cap)
        for k,v in old.items():
            if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,s[k])

    def test_loop_and_completed_throat_never_charge_body_again(self):
        # Two full source branches connected through the central source, with
        # a separately prescribed loop edge in the original network.
        from step9c_verification_cases import fixture,snapshot
        pn,cap=fixture(conns=[[0,1],[0,2],[1,2]],coords=np.array([[0,0,0],[1,0,0],[0,1,0]])*200e-6,pressures=[8000,3000,5000])
        old=snapshot(pn,full=[0,1,2],throat_full=[0,1])
        po=np.full(3,77,int);to=np.array([77,77,-1]);contacts=np.array([[True,True],[True,True],[False,False]])
        s=build_evolution_state(pn,old,cap,pore_owner=po,throat_owner=to,endpoint_contact=contacts,
            source_pore=np.array([0,0,-1]),target_pore=np.array([1,2,-1]))
        e=evaluate_event(pn,s,cap,{'source_pore_id':1,'target_pore_id':2,'candidate_throat_id':2})
        self.assertEqual(e['event_type'],'same_cluster_throat_fill');self.assertEqual(e['total_event_deficit_m3'],1e-16)
        complete=evaluate_event(pn,s,cap,{'source_pore_id':0,'target_pore_id':1,'candidate_throat_id':0})
        self.assertEqual(complete['status'],'completed');self.assertEqual(complete['total_event_deficit_m3'],0)

    def test_invalid_source_owner_direction_and_excluded_inventory(self):
        pn,cap,s=case(full=[0],throat_partial={1:.4},attach=[(1,0,2,False)])
        with self.assertRaises(ValueError):
            build_evolution_state(pn,s,cap,pore_owner=s['pore.liquid_owner_id'],throat_owner=np.array([-1,90,-1,-1,-1]),
                endpoint_contact=s['throat.endpoint_contact'],source_pore=s['throat.invasion_source_pore'],target_pore=s['throat.invasion_target_pore'])
        bad=copy.deepcopy(cap);bad['pore.invasion_eligible'][0]=False
        with self.assertRaises(ValueError):validate_evolution_state(pn,s,bad)


class TestPendingEvents(DisposableProjects):
    def test_same_target_different_throats_exclusive_prescribed_order(self):
        pn,cap,s=case(full=[0,5]);a=make_pending_event(pn,s,cap,outward(),event_id='a')
        b=make_pending_event(pn,s,cap,outward(5,2,4),event_id='b')
        r=reserve_pending_events(pn,s,cap,[a,b],prescribed_order=['a','b'])
        self.assertEqual(sum(c['kind']=='pore' and c['id']==2 for c in r['claims']),1)
        self.assertEqual(r['claims'][0]['event_id'],'a') # prescribed order, not globally lower Pc(b)
        self.assertTrue(any(g['kind']=='pore' for g in r['conflicts']))
        reverse=reserve_pending_events(pn,s,cap,[a,b],prescribed_order=['b','a'])
        self.assertTrue(all(c['event_id']=='b' for c in reverse['claims']))

    def test_opposite_owners_same_throat_conflict_no_merge(self):
        pn,cap,s=case(full=[0,2]);events=[make_pending_event(pn,s,cap,outward(),event_id='a'),make_pending_event(pn,s,cap,outward(2,0,1),event_id='b')]
        r=reserve_pending_events(pn,s,cap,events)
        self.assertEqual(len(r['claims']),1);self.assertEqual(r['conflicts'][0]['kind'],'throat')
        self.assertEqual(s['physical_cluster_count'],2)

    def test_reservation_does_not_create_liquid_and_roundtrip(self):
        pn,cap,s=case(full=[0]);event=make_pending_event(pn,s,cap,outward(),event_id='e')
        r=reserve_pending_events(pn,s,cap,[event]);loaded=pending_from_json(pending_to_json(r['events']),pn,s,cap)
        self.assertEqual(loaded,r['events']);self.assertEqual(s['throat.liquid_volume'][1],0)
        text=json.loads(pending_to_json(r['events']));text['events'][0]['total_event_deficit_m3']=0
        with self.assertRaises(ValueError):pending_from_json(json.dumps(text),pn,s,cap)

    def test_new_target_nucleus_reclassifies_without_stealing_inventory(self):
        pn,cap,s=case(full=[0],throat_partial={1:.4},attach=[(1,0,2,False)])
        e=make_pending_event(pn,s,cap,outward(),event_id='e')
        pn2,cap2,changed=case(full=[0],partial={2:.5},throat_partial={1:.4},attach=[(1,0,2,False)])
        stale=refresh_pending(pn2,changed,cap2,e);self.assertEqual(stale['status'],'blocked')
        fresh=refresh_pending(pn2,changed,cap2,e,allow_revalidation=True)
        self.assertEqual(fresh['event_type'],'cluster_connection');self.assertEqual(fresh['owner_id'],10)
        np.testing.assert_allclose(fresh['total_event_deficit_m3'],.06e-15,rtol=1e-13,atol=0)
        self.assertEqual(changed['pore.liquid_owner_id'][2],12);self.assertEqual(fresh['resources'],[{'kind':'throat','id':1}])

    def test_throat_completion_forces_interface_revalidation(self):
        pn,cap,s=case(full=[0],throat_partial={1:.4},attach=[(1,0,2,False)])
        e=make_pending_event(pn,s,cap,outward(),event_id='e')
        pn2,cap2,front=case(full=[0],throat_full=[1],attach=[(1,0,2,False)])
        fresh=refresh_pending(pn2,front,cap2,e,allow_revalidation=True)
        self.assertEqual(fresh['status'],'at_target');self.assertTrue(fresh['requires_rate_revalidation'])
        self.assertEqual(fresh['total_event_deficit_m3'],1e-15)
        with self.assertRaises(ValueError):transition_pending(pn,s,cap,e,'completed')

    def test_pending_remap_retains_multiple_body_obligations(self):
        pn,cap,s=case(full=[0],partial={2:.5,3:.4},throat_full=[1,2],attach=[(1,0,2,False),(2,0,3,False)])
        es=[make_pending_event(pn,s,cap,outward(),event_id='body2',initiation_key=2),
            make_pending_event(pn,s,cap,outward(0,3,2),event_id='body3',initiation_key=1)]
        contacts=s['throat.endpoint_contact'].copy();contacts[[1,2]]=True
        joined=remap_prescribed_contact(pn,s,cap,contacts)
        remapped=remap_pending_after_prescribed_contact(pn,joined,cap,es)
        self.assertEqual([e['event_id'] for e in remapped],['body3','body2'])
        self.assertTrue(all(e['owner_id']==10 for e in remapped))
        r=reserve_pending_events(pn,joined,cap,remapped)
        self.assertEqual(len(r['claims']),2);self.assertEqual({c['id'] for c in r['claims']},{2,3})

    def test_cancelled_and_duplicate_stale_claims_no_inventory_loss(self):
        pn,cap,s=case(full=[0]);e=make_pending_event(pn,s,cap,outward(),event_id='e')
        r=reserve_pending_events(pn,s,cap,[e]);cancel=transition_pending(pn,s,cap,r['events'][0],'cancelled')
        released=reserve_pending_events(pn,s,cap,[cancel],claims=r['claims'])
        self.assertFalse(released['claims']);self.assertEqual(len(released['released_claims']),2)
        self.assertEqual(s['pore.liquid_volume'][0],1e-15)
        with self.assertRaises(ValueError):reserve_pending_events(pn,s,cap,r['events'],claims=r['claims']*2)

    def test_existing_attachment_cannot_be_reserved_from_other_end(self):
        pn,cap,s=case(full=[0,2],throat_partial={1:.4},attach=[(1,0,2,False)])
        original=make_pending_event(pn,s,cap,outward(),event_id='source')
        other=make_pending_event(pn,s,cap,outward(2,0,1),event_id='opposite')
        self.assertEqual(other['status'],'blocked');self.assertEqual(other['reason'],'existing_attachment_owned_elsewhere')
        r=reserve_pending_events(pn,s,cap,[original,other],prescribed_order=['opposite','source'])
        self.assertTrue(all(c['event_id']=='source' for c in r['claims']))
        self.assertEqual(s['throat.liquid_owner_id'][1],10)

    def test_merged_pending_order_used_by_actual_candidate_api(self):
        pn,cap,s=case(full=[0],partial={2:.5,3:.4},throat_full=[1,2],attach=[(1,0,2,False),(2,0,3,False)])
        es=[make_pending_event(pn,s,cap,outward(),event_id='later',initiation_key=2),
            make_pending_event(pn,s,cap,outward(0,3,2),event_id='earlier',initiation_key=1)]
        contacts=s['throat.endpoint_contact'].copy();contacts[[1,2]]=True
        joined=remap_prescribed_contact(pn,s,cap,contacts)
        r=select_reduced_invasion_candidates(pn,joined,cap,pending_events=es)
        self.assertEqual(r['records'][0]['event_id'],'earlier')

    def test_illegal_transition_bad_serialized_ids_and_claims(self):
        pn,cap,s=case(full=[0]);e=make_pending_event(pn,s,cap,outward(),event_id='e')
        with self.assertRaises(ValueError):transition_pending(pn,s,cap,e,'filling_pore')
        bad=copy.deepcopy(e);bad['target_pore_id']=-1
        with self.assertRaises(ValueError):pending_from_json(pending_to_json([bad]),pn,s,cap)
        reserved=reserve_pending_events(pn,s,cap,[e])['events'][0]
        bad=copy.deepcopy(reserved);bad['claims'][0]['owner_id']=999
        with self.assertRaises(ValueError):pending_from_json(pending_to_json([bad]),pn,s,cap)


class TestOwnedInterfaces(DisposableProjects):
    def test_full_front_empty_target_evaporation_belongs_to_supply(self):
        pn,cap,s=case(full=[0],throat_full=[1],attach=[(1,0,2,False)])
        # Keep gas only on target p2 -> p5, plus independent channel anchors.
        g=np.ones(pn.Nt);mapping=interface_ownership(pn,s,cap,g)
        self.assertEqual(mapping['pore.interface_owner_id'][2],10);self.assertTrue(mapping['pore.supplied_empty_interface'][2])
        d=solve_physical_vapor_diagnostic(pn,s,dry_conductance=g,saturation_log_xb=np.full(pn.Np,-.2),
            channel_pores=np.array([1,3,4,5]),channel_log_xb=-.1,bottom_pores=np.array([],int),bottom_rates=np.array([]),interface_ownership=mapping)
        self.assertLess(d['pore.liquid_phase_change_rate_mol_per_s'][2],0)
        np.testing.assert_allclose(d['vapor_mass_balance_residual_mol_per_s'],0,atol=1e-13)
        self.assertEqual(s['pore.liquid_volume'][2],0);self.assertEqual(d['throat.active_vapor_conductance'][1],0)

    def test_empty_reservation_does_not_allow_evaporation(self):
        pn,cap,s=case(active=[0]);e=make_pending_event(pn,s,cap,{'target_pore_id':0,'candidate_throat_id':None},event_id='n')
        reserve_pending_events(pn,s,cap,[e]);mapping=interface_ownership(pn,s,cap,np.ones(pn.Nt))
        self.assertTrue(np.all(mapping['pore.interface_owner_id']==-1))
        d=solve_physical_vapor_diagnostic(pn,s,dry_conductance=np.ones(pn.Nt),saturation_log_xb=np.full(pn.Np,-.2),
            channel_pores=np.array([1,3,4,5]),channel_log_xb=-.1,bottom_pores=np.array([],int),bottom_rates=np.array([]),interface_ownership=mapping)
        self.assertFalse(d['pore.liquid_phase_change_rate_mol_per_s'].any())

    def test_ambiguous_front_and_no_gas_terminal(self):
        pn,cap,s=case(full=[0,5],throat_full=[1,4],attach=[(1,0,2,False),(4,5,2,False)])
        m=interface_ownership(pn,s,cap,np.ones(pn.Nt));self.assertFalse(m['executable']);self.assertTrue(m['ambiguous'])
        pn,cap,s=case(full=[0],throat_full=[1],attach=[(1,0,2,False)])
        g=np.ones(pn.Nt);g[4]=0;m=interface_ownership(pn,s,cap,g)
        self.assertTrue(m['pore.gas_inaccessible_interface'][2])
        d=solve_physical_vapor_diagnostic(pn,s,dry_conductance=g,saturation_log_xb=np.full(pn.Np,-.2),
            channel_pores=np.array([1,3,4,5]),channel_log_xb=-.1,bottom_pores=np.array([],int),bottom_rates=np.array([]),interface_ownership=m)
        self.assertEqual(d['pore.liquid_phase_change_rate_mol_per_s'][2],0)


if __name__=='__main__':unittest.main()
