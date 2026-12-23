import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from step9c_verification_cases import fixture,snapshot,benchmark_native_ip
from openpnm_project.steps.reduced_invasion_candidates import select_reduced_invasion_candidates as select
from openpnm_project.diagnostics.reduced_invasion import export_invasion_candidates


def available(result):return [r for r in result['records'] if r['candidate_available']]


class TestReducedInvasionCandidates(unittest.TestCase):
    def test_empty_seed_and_equilibrium_constraints_are_not_full_inlets(self):
        pn,cap=fixture();seeds=np.array([True,True,False,False,False,False])
        st=snapshot(pn,seeds=seeds);st['pore.active_equilibrium_interface'][seeds]=True
        st['pore.diagnostic_condensation_rate']=np.ones(pn.Np) # explicitly irrelevant to capillary authorization
        r=select(pn,st,cap)
        self.assertEqual(r['reason'],'no_physical_clusters');self.assertEqual(r['selected_candidate_count'],0)
        self.assertFalse(st['pore.liquid_volume'].any())

    def test_partial_not_ready_full_ready_branching_then_new_accessible(self):
        pn,cap=fixture();partial=snapshot(pn,partial={0:.99})
        r=select(pn,partial,cap);self.assertEqual(r['records'][0]['reason'],'no_growth_ready_eligible_source')
        first=available(select(pn,snapshot(pn,full=[0]),cap))[0]
        self.assertEqual((first['candidate_throat_id'],first['target_pore_id']),(1,2))
        np.testing.assert_allclose(first['entry_pressure_pa'],3000,rtol=1e-13)
        second=available(select(pn,snapshot(pn,full=[0,2],throat_full=[1]),cap))[0]
        self.assertEqual((second['candidate_throat_id'],second['target_pore_id']),(4,5))
        np.testing.assert_allclose(second['entry_pressure_pa'],2000,rtol=1e-13)

    def test_cheapest_excluded_throat_target_and_boundary(self):
        pn,cap=fixture();st=snapshot(pn,full=[0])
        c=copy.deepcopy(cap);c['throat.invasion_eligible'][1]=False;c['throat.domain_excluded'][1]=True
        self.assertEqual(available(select(pn,st,c))[0]['candidate_throat_id'],2)
        c=copy.deepcopy(cap);c['pore.invasion_eligible'][2]=False;c['pore.channel_boundary'][2]=True
        incident=np.any(pn.conns==2,axis=1);c['throat.invasion_eligible'][incident]=False;c['throat.channel_boundary_incident'][incident]=True
        self.assertEqual(available(select(pn,st,c))[0]['candidate_throat_id'],2)

    def test_union_ready_sources_same_cluster_loop_dedup(self):
        pn,cap=fixture(conns=[[0,1],[0,2],[1,2]],coords=np.array([[0,0,0],[1,0,0],[0,1,0]])*200e-6,
                        pressures=[8000,3000,5000])
        r=select(pn,snapshot(pn,full=[0,1,2],throat_full=[0,1]),cap)
        a=available(r)[0];self.assertEqual(a['event_type'],'same_cluster_throat_fill')
        self.assertEqual(a['candidate_throat_id'],2);self.assertEqual(a['frontier_count'],1)
        self.assertEqual((a['source_pore_id'],a['target_pore_id']),(1,2))

    def test_independent_partial_full_clusters_and_shared_conflict(self):
        pn,cap=fixture()
        p=snapshot(pn,full=[0],partial={2:.5});r=select(pn,p,cap)
        a=available(r)[0];self.assertEqual(a['event_type'],'cluster_connection');self.assertEqual(a['target_state'],'partial')
        # Both owners choose their shared 3 kPa throat in this distinct
        # fixture; the branching example's 2 kPa side path would win for owner 1.
        pn,cap=fixture(pressures=np.array([8,3,5,7,9])*1000)
        full=snapshot(pn,full=[0,2]);before=copy.deepcopy(full);r=select(pn,full,cap)
        self.assertEqual(len(available(r)),2)
        self.assertTrue(all(a['shared_candidate_conflict'] for a in available(r)))
        self.assertEqual(r['shared_throat_conflicts'][0]['physical_cluster_ids'],[0,1])
        for k,v in full.items():
            if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,before[k])

    def test_exact_tie_stable_ids_no_near_tie_promotion_and_enumeration(self):
        pn,cap=fixture();cap['throat.entry_pressure'][:4]=[3000,3000,5000,7000]
        st=snapshot(pn,full=[0]);a=available(select(pn,st,cap))[0]
        self.assertEqual(a['candidate_throat_id'],0);self.assertEqual(a['equal_minimum_count'],2)
        query=pn.find_neighbor_throats
        with patch.object(pn,'find_neighbor_throats',side_effect=lambda *a,**k:query(*a,**k)[::-1]):
            self.assertEqual(available(select(pn,st,cap))[0],a)
        cap['throat.entry_pressure'][0]=np.nextafter(3000,np.inf)
        self.assertEqual(available(select(pn,st,cap))[0]['candidate_throat_id'],1)
        # Reverse stored endpoint orientation: same throat and physical source.
        pn['throat.conns']=pn.conns[:,::-1].copy();cap['throat.conns']=pn.conns.copy()
        self.assertEqual(available(select(pn,st,cap))[0]['candidate_throat_id'],1)

    def test_dead_end_occupied_throats_no_fake_index_and_header_export(self):
        pn,cap=fixture();st=snapshot(pn,full=range(6),throat_full=range(5));r=select(pn,st,cap)
        self.assertEqual(r['selected_candidate_count'],0);self.assertIsNone(r['records'][0]['candidate_throat_id'])
        self.assertEqual(r['records'][0]['reason'],'no_eligible_frontier')
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root/'tmp') as tmp:
            paths=export_invasion_candidates(select(pn,snapshot(pn),cap),tmp)
            self.assertEqual(len(paths[1].read_text().splitlines()),1)

    def test_unresolved_partial_orphan_full_without_contact_and_tiny_inventory(self):
        pn,cap=fixture()
        for st in (snapshot(pn,full=[0],throat_partial={1:.5}),snapshot(pn,throat_partial={1:.5}),
                   snapshot(pn,full=[0],throat_full=[1]),snapshot(pn,throat_full=[1])):
            r=select(pn,st,cap);self.assertGreater(r['unsupported_continuation_count'],0)
            self.assertTrue(any(x['reason'].startswith('unsupported_') for x in r['excluded_or_unsupported_frontier']))
            self.assertFalse(any(x['candidate_throat_id']==1 for x in r['frontier']))
        r=select(pn,snapshot(pn,full=[0],throat_partial={1:1e-14}),cap)
        self.assertGreater(r['unsupported_continuation_count'],0)

    def test_invalid_inputs_and_preservation(self):
        pn,cap=fixture();st=snapshot(pn,full=[0]);before=copy.deepcopy(st)
        arrays={k:v.copy() for k,v in pn.items()};members=[id(o) for o in pn.project]
        for key in ('throat.entry_pressure','throat.invasion_eligible'):
            bad=copy.deepcopy(cap)
            if key.endswith('pressure'):bad[key][1]=np.nan
            else:bad[key]=[True]
            with self.assertRaises(ValueError):select(pn,st,bad)
        bad=copy.deepcopy(st);bad['pore.full'][0]=False
        with self.assertRaises(ValueError):select(pn,bad,cap)
        bad=copy.deepcopy(st);bad['pore.physical_cluster_id'][2]=0
        with self.assertRaises(ValueError):select(pn,bad,cap)
        bad=copy.deepcopy(st);bad['pore.nucleus_id']=bad['pore.nucleus_id'].astype(float)
        with self.assertRaises(ValueError):select(pn,bad,cap)
        r=select(pn,st,cap)
        for k,v in st.items():
            if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,before[k])
        for k,v in arrays.items():np.testing.assert_array_equal(v,pn[k])
        self.assertEqual(members,[id(o) for o in pn.project]);self.assertEqual(r['elapsed_time_change_s'],0)

    def test_native_ip_branching_and_loop_equivalence(self):
        for loop in (False,True):
            r=benchmark_native_ip(loop=loop)
            self.assertEqual(r['matched_steps'],5);self.assertTrue(r['benchmark_passed'])


if __name__=='__main__':unittest.main()
