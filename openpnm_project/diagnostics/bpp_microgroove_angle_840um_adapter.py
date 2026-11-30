"""Scoped, case-gated A840 compatibility without editing frozen G2a/G2c files.

The serial opt-in runners enter this context explicitly. No algorithm, source,
conductance formula or boundary condition is replaced. Other domains delegate
to the original functions; every binding is restored even on an exception.
"""
from contextlib import contextmanager, ExitStack
from threading import RLock
from unittest.mock import patch

import numpy as np

from . import bpp_microgroove_g2d as g
from ..geometry import bpp_microgroove_transport_properties as t

LOCK=RLock()
ORIGINAL_GEOMETRY=t._connection_geometry
ORIGINAL_REFRESH=t.refresh_transport_properties
ORIGINAL_SUMMARY=g.heat_stage.summarize_solution


def is_angle_domain(case):
    return np.isclose(case['meta']['resolved_geometry']['lx_m'],840e-6,rtol=0,atol=g.TOL.coordinate_direction_m)


def connection_geometry(bundle,parameters):
    builder=bundle.get('transport_geometry_builder')
    if builder is not None:
        if not is_angle_domain(bundle):raise ValueError('A840 geometry adapter used outside its domain')
        return builder(bundle,parameters)
    return ORIGINAL_GEOMETRY(bundle,parameters)


def refresh(case,temperature):
    if not is_angle_domain(case):return ORIGINAL_REFRESH(case,temperature)
    original=case['interface_rows_by_throat']
    rows={}
    for throat,row in original.items():
        rows[throat]=dict(row)
        if 'overlap_centroid_xy_m' in row:
            x,y=row['overlap_centroid_xy_m']
            # The legacy refresh reads the midpoint of these bounds only.
            # Pass the exact polygon centroid through that read-only interface;
            # actual polygons/bounds and overlap areas remain in original rows.
            rows[throat]['overlap_bounds_xy_m']=[x,x,y,y]
    case['interface_rows_by_throat']=rows
    try:
        return ORIGINAL_REFRESH(case,temperature)
    finally:
        case['interface_rows_by_throat']=original


def summarize(case,name,**kwargs):
    result=ORIGINAL_SUMMARY(case,name,**kwargs)
    if not is_angle_domain(case):return result
    pn=case['network'];heat=case['thermal_algorithm'];mapping=case['surface_mapping']
    fraction=mapping['area_flat_rib_m2']/mapping['area_total_m2']
    full=mapping['surface_pore_ids'][fraction>=1-g.TOL.geometry_area_relative]
    partial=mapping['surface_pore_ids'][(fraction>g.TOL.geometry_area_relative)&(fraction<1-g.TOL.geometry_area_relative)]
    bottom=np.zeros(pn.Np,bool);bottom[case['meta']['bottom_face']]=True
    source=result['arrays']['pore_heat_input_W']
    result['checks']['original_240_heat_source_pores']=bool(bottom.sum()==630 and np.array_equal(np.flatnonzero(np.isfinite(heat['pore.bc.rate'])),np.flatnonzero(bottom)) and not np.any(source[~bottom]))
    result['checks']['full_partial_counts']=bool(np.array_equal(case['full_rib_pores'],full) and np.array_equal(case['partial_rib_pores'],partial))
    result['summary']['status']='PASS' if all(result['checks'].values()) else 'FAIL'
    return result


@contextmanager
def angle_study_transport_context():
    """Install only the geometry/validation bridge for a serial opt-in run."""
    with LOCK, ExitStack() as stack:
        stack.enter_context(patch.object(t,'_connection_geometry',connection_geometry))
        for module in (t,g,g.heat_stage):
            stack.enter_context(patch.object(module,'refresh_transport_properties',refresh))
        stack.enter_context(patch.object(g.heat_stage,'summarize_solution',summarize))
        yield
