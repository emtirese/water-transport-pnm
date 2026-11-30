"""Pure saved-array/CSV diagnostics for the A840 axial-BC comparison."""
import csv
from pathlib import Path
import numpy as np
from .bpp_microgroove_angle_840um_upper_half import upper_half_profiles,CASES


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_case(folder,mode,name):
    with np.load(Path(folder)/mode/('case_'+name)/'fields.npz',allow_pickle=False) as f:
        return {k:f[k].copy() for k in f.files}


def metric(result,mode,name,flat_rh):
    a=result['arrays'];s=result['summary'];m=a['pore_under_rib'];v=a['pore_volume_m3'][m]
    return {'mode':mode,'case':name,'mean_under_rib_RH':s['under_rib_RH_volume_mean'],
            'mean_under_rib_RH_percent':100*s['under_rib_RH_volume_mean'],
            'groove_benefit_pp':100*(flat_rh-s['under_rib_RH_volume_mean']),
            'GDL_supersaturated_volume_fraction':s['GDL_supersaturated_volume_fraction'],
            'under_rib_supersaturated_volume_fraction':s['under_rib_supersaturated_volume_fraction'],
            'continuous_under_rib_exceedance':float(np.average(np.maximum(a['relative_humidity'][m]-1,0),weights=v)),
            'generation_mol_per_s':s['generation_mol_per_s'],'groove_outlet_mol_per_s':s['groove_outlet_mol_per_s'],
            'groove_exit_percent':100*s['groove_removal_fraction'],'conventional_outlet_mol_per_s':s['conventional_outlet_mol_per_s'],
            'heat_input_W':s['heat_input_W'],'CL_temperature_K':s['CL_temperature_volume_mean_K'],
            'mass_residual_mol_per_s':s['mass_residual_mol_per_s'],'mass_residual_relative':s['mass_residual_normalized'],
            'mass_tolerance_mol_per_s':s['mass_tolerance_mol_per_s'],'energy_residual_W':s['energy_residual_W'],
            'energy_residual_relative':s['energy_residual_normalized'],'energy_tolerance_W':s['energy_tolerance_W'],
            'local_mass_residual_max_mol_per_s':s['vapor_local_residual_max_mol_per_s'],
            'local_energy_residual_max_W':s['local_residual_max_absolute_W'],
            'seam_count':int(a['throat_periodic_x'].sum()),'GDL_throat_count':int(a['throat_gdl'].sum())}


def profiles(folder,modes):
    folder=Path(folder);xrows=[];upper=[];maps=[]
    for mode in modes:
        arrays={n:load_case(folder,mode,n) for n in CASES}
        for row in upper_half_profiles(arrays):upper.append({'mode':mode,**row})
        for name,a in arrays.items():
            xyz=a['coords'];gd=a['pore_gdl'];v=a['pore_volume_m3'];rh=a['relative_humidity']
            for x in np.unique(xyz[gd,0]):
                m=gd&np.isclose(xyz[:,0],x,atol=1e-15,rtol=0)&(xyz[:,1]>=360e-6)&(xyz[:,1]<840e-6)
                xrows.append({'mode':mode,'case':name,'x_um':float(x*1e6),'pore_count':int(m.sum()),'RH_percent':100*float(np.average(rh[m],weights=v[m]))})
            for i in np.flatnonzero(gd&np.isclose(xyz[:,2],300e-6,atol=1e-15,rtol=0)):
                maps.append({'mode':mode,'case':name,'pore_id':int(i),'x_um':float(xyz[i,0]*1e6),'y_um':float(xyz[i,1]*1e6),'RH_percent':100*float(rh[i]),'diameter_um':float(a['pore_diameter_m'][i]*1e6)})
    target=folder/'comparison'
    write_csv(target/'under_rib_RH_vs_x.csv',xrows);write_csv(target/'upper_half_RH_vs_y.csv',upper);write_csv(target/'top_GDL_RH_maps.csv',maps)
    if len(modes)==2:
        shifts=[]
        for name in CASES:
            left=[r for r in xrows if r['mode']=='no_flux' and r['case']==name]
            right=[r for r in xrows if r['mode']=='periodic' and r['case']==name]
            for f,p in zip(left,right):
                if f['x_um']!=p['x_um']:raise ValueError('Unmatched x profiles')
                shifts.append({'case':name,'x_um':f['x_um'],'BC_shift_pp':p['RH_percent']-f['RH_percent']})
        write_csv(target/'under_rib_local_BC_shifts.csv',shifts)
    return xrows,upper,maps
