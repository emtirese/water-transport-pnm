"""Physical scale bars for orthographic renderings in SI coordinate metres."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ScaleBarConfig:
    visible: bool = True
    length_m: float = 200e-6
    unit: str = 'um'
    domain_dimensions: bool = False
    show_orientation: bool = True
    def __post_init__(self):
        if not math.isfinite(self.length_m) or self.length_m <= 0:raise ValueError('Scale bar length must be positive')
        if self.unit not in ('m','mm','um'):raise ValueError('Unknown scale unit')


def orthographic_scale_pixels(length_m, height_px, parallel_scale_m, *, orthographic=True):
    if not orthographic:raise ValueError('A constant scale bar requires orthographic projection')
    if not all(math.isfinite(x) and x>0 for x in (length_m,height_px,parallel_scale_m)):raise ValueError('Positive finite scale inputs required')
    return length_m*height_px/(2*parallel_scale_m)


def scale_bar_label(config):
    factor={'m':1,'mm':1e3,'um':1e6}[config.unit]
    return f'{config.length_m*factor:g} '+({'um':'µm'}.get(config.unit,config.unit))


def domain_dimensions_label(metadata, config):
    """Use explicit physical domain dimensions; pore-center bounds are not a domain."""
    if not config.domain_dimensions:return None
    dims=metadata.get('domain_dimensions_m')
    if dims is None:raise ValueError('Physical domain dimensions are unavailable')
    if len(dims)!=3 or any(not math.isfinite(float(x)) or float(x)<=0 for x in dims):raise ValueError('Invalid physical domain dimensions')
    factor={'m':1,'mm':1e3,'um':1e6}[config.unit]
    return ' × '.join(f'{float(x)*factor:g}' for x in dims)+' '+({'um':'µm'}.get(config.unit,config.unit))
