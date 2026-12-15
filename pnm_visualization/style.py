"""Publication styles and relative-humidity color scale."""
from contextlib import contextmanager
import numpy as np

@contextmanager
def style_context(preset='journal'):
    import matplotlib as mpl
    sizes={'journal':9,'poster':12,'presentation':14}
    if preset not in sizes: raise ValueError('Unknown preset')
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':sizes[preset], 'figure.facecolor':'white','savefig.dpi':300}):
        yield


def rh_scale(values, limits=None):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    a=np.asarray(values,dtype=float); a=a[np.isfinite(a)]
    if not len(a): raise ValueError('No valid RH values')
    lo,hi=limits if limits is not None else (float(a.min()),float(a.max()))
    if hi <= lo: hi=lo+1e-12
    base=LinearSegmentedColormap.from_list('rh_base',['#1a4f9f','#5f9fe0','#e6aa87','#b21f2d'])
    over=LinearSegmentedColormap.from_list('rh_over',['#ffe4f2','#f5a5d9','#df56ba','#ab168e','#5a0049'])
    x=np.linspace(0,1,4096); val=lo+x*(hi-lo)
    # Use the complete established base scale up to the threshold; above it
    # retain graded supersaturation without clipping the underlying values.
    b=base(np.clip((val-lo)/((hi if hi <= 1 else max(1.0,hi)) - lo),0,1))
    if hi>1:
        m=val>1; b[m]=over(np.clip((val[m]-1)/(hi-1),0,1))
    return LinearSegmentedColormap.from_list('rh_publication',b,N=4096), Normalize(lo,hi,clip=False)
