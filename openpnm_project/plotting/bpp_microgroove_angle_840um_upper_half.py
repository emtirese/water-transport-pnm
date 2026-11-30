"""Saved-field-only A840 Figure 2 extension: upper-half x-z averages."""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .bpp_microgroove_g2d_realization_robustness import read

CASES=('F0_Flat','F1_90deg','F2_60deg','F3_45deg')
COLORS=('#275675','#C66336','#14837B','#8D4E72')
UPPER_Z_M=np.array([180,220,260,300])*1e-6


def upper_half_profiles(arrays):
    """Use identical original pore IDs, cell coordinates and volume weights."""
    flat=arrays[CASES[0]]
    ids=np.flatnonzero(flat['pore_gdl'])
    xyz=flat['coords'][ids]
    volumes=flat['pore_volume_m3'][ids]
    if not np.isfinite(volumes).all() or np.any(volumes<=0):
        raise ValueError('Original GDL pore volumes must be finite and positive')
    ys=np.unique(xyz[:,1])
    if len(ids)!=5040 or len(ys)!=30:
        raise ValueError('Expected the original 21 x 30 x 8 A840 GDL')
    for name in CASES:
        a=arrays[name];other=np.flatnonzero(a['pore_gdl'])
        np.testing.assert_array_equal(other,ids)
        np.testing.assert_array_equal(a['coords'][other],xyz)
        np.testing.assert_array_equal(a['pore_volume_m3'][other],volumes)
        if np.any(a['pore_groove'][other]) or np.any(a['pore_channel_mouth'][other]):
            raise ValueError('Synthetic groove or reservoir included in original GDL')
    rows=[]
    for y in ys:
        mask=np.isclose(xyz[:,1],y,rtol=0,atol=1e-15)&np.any(np.isclose(xyz[:,2,None],UPPER_Z_M[None,:],rtol=0,atol=1e-15),axis=1)
        if mask.sum()!=84 or len(np.unique(xyz[mask,0]))!=21:
            raise ValueError('Expected 21 x 4 = 84 original GDL pores per y')
        np.testing.assert_allclose(np.unique(xyz[mask,2]),UPPER_Z_M,rtol=0,atol=1e-15)
        weights=volumes[mask]/volumes[mask].sum()
        np.testing.assert_allclose(weights.sum(),1,rtol=0,atol=1e-14)
        means={}
        for name in CASES:
            rh=arrays[name]['relative_humidity'][ids][mask]
            if not np.isfinite(rh).all():raise ValueError('Nonfinite saved RH')
            means[name]=float(np.dot(weights,rh))
        for name in CASES:
            rows.append({'case':name,'y_m':float(y),'y_um':float(y*1e6),
                         'z_layers_um':'180;220;260;300','original_GDL_pore_count':int(mask.sum()),
                         'selected_pore_volume_m3':float(volumes[mask].sum()),
                         'normalized_weight_sum':float(weights.sum()),
                         'mean_RH':means[name],'mean_RH_percent':100*means[name],
                         'flat_mean_RH':means[CASES[0]],'delta_RH_pp':100*(means[name]-means[CASES[0]])})
    return rows


def plot_figure2(folder, output_dir=None):
    """Replot only Figure 2 plus standalone C; no simulation imports or calls."""
    folder=Path(folder);dest=Path(output_dir) if output_dir else folder
    dest.mkdir(parents=True,exist_ok=True)
    arrays={}
    for name in CASES:
        with np.load(folder/(name+'.npz'),allow_pickle=False) as f:
            arrays[name]={k:f[k].copy() for k in ('pore_gdl','pore_groove','pore_channel_mouth','coords','pore_volume_m3','relative_humidity')}
    upper=upper_half_profiles(arrays)
    lateral={n:read(folder/(n+'_lateral.csv')) for n in CASES}
    # Retain the original A/B data and plot conventions, including delta limits.
    panels=[]
    for z in (20e-6,300e-6):
        panel={}
        for name in CASES:
            rows=[r for r in lateral[name] if float(r['z_m'])==z]
            panel[name]=(np.array([float(r['y_m'])*1e6 for r in rows]),np.array([float(r['RH_percent']) for r in rows]))
            if len(rows)!=30:raise ValueError('Expected 30 saved A/B profile positions')
            np.testing.assert_array_equal(panel[name][0],panel[CASES[0]][0])
        panels.append(panel)
    delta_limit=max(float(abs(p[n][1]-p[CASES[0]][1]).max()) for p in panels for n in CASES[1:])*1.1
    panels.append({name:(np.array([r['y_um'] for r in upper if r['case']==name]),np.array([r['mean_RH_percent'] for r in upper if r['case']==name])) for name in CASES})

    def draw(top,bottom,panel,title,limit):
        for name,color in zip(CASES,COLORS):
            y,rh=panel[name]
            top.plot(y,rh,color=color,ls='--' if name==CASES[0] else '-',marker='o',ms=3,label=name)
            if name!=CASES[0]:bottom.plot(y,rh-panel[CASES[0]][1],color=color,marker='o',ms=3,label=name+' − flat')
        for ax in (top,bottom):
            ax.axvspan(360,840,color='#EDF1F4',zorder=0)
            for edge in (360,840):ax.axvline(edge,color='.5',ls='--',lw=.8)
            ax.set(xlim=(0,1200));ax.set_xticks(np.arange(0,1201,120))
        top.axhline(100,color='.5',ls=':');top.set(ylabel='Volume-weighted RH [%]',title=title);top.legend(fontsize=8)
        bottom.axhline(0,color='.5');bottom.set(xlabel='y [µm]',ylabel='ΔRH [pp]',ylim=(-limit,limit))

    fig,axes=plt.subplots(2,3,figsize=(19.5,8),layout='constrained',gridspec_kw={'height_ratios':[3,1]},sharex='col')
    titles=('z/δGDL = 0.0625 [-]','z/δGDL = 0.9375 [-]','C  Upper-half GDL: x–z plane average\n0.5 < z/δGDL < 1')
    climit=max(delta_limit,max(float(abs(panels[2][n][1]-panels[2][CASES[0]][1]).max()) for n in CASES[1:])*1.1)
    for col,(panel,title) in enumerate(zip(panels,titles)):
        draw(axes[0,col],axes[1,col],panel,title,delta_limit if col<2 else climit)
    paths=[]
    for ext in ('png','svg'):
        path=dest/('Fig2_all_angles_channel_rib_channel_RH.'+ext);fig.savefig(path,dpi=300);paths.append(path)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(7.5,8),layout='constrained',gridspec_kw={'height_ratios':[3,1]},sharex=True)
    draw(axes[0],axes[1],panels[2],titles[2],climit)
    for ext in ('png','svg'):
        path=dest/('Fig2C_upper_half_plane_averaged_RH.'+ext);fig.savefig(path,dpi=300);paths.append(path)
    plt.close(fig)
    path=dest/'Fig2C_upper_half_plane_averaged_RH.csv'
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(upper[0]));writer.writeheader();writer.writerows(upper)
    paths.append(path)
    return paths


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    for path in plot_figure2(parser.parse_args().folder):print(path)
