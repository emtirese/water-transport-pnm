"""Display-only rendering configuration, independent of geometry conventions."""
from dataclasses import dataclass

@dataclass(frozen=True)
class VisualizationConfig:
    elevation: float = 26.0
    azimuth: float = -78.0
    orthographic: bool = True
    window_size: tuple = (1800,1500)
    background: str = 'white'
    pore_scale: float = 1.0
    throat_scale: float = 1.0
    show_pores: bool = True
    show_throats: bool = True
    pore_opacity: float = 1.0
    throat_opacity: float = 0.88
    interior_pore_opacity: float = 0.48
    interior_throat_opacity: float = 0.28
    colormap: object = None
    color_limits: object = None
    edge_coloring: str = 'neutral'
    anti_aliasing: bool = True
    throat_sides: int = 8
    show_scalar_bar: bool = True
    show_orientation_axes: bool = False
    frame_full_geometry: bool = False

    def __post_init__(self):
        if self.pore_scale <= 0 or self.throat_scale <= 0: raise ValueError('Display scales must be positive')
        if self.edge_coloring not in ('neutral','endpoint_mean'): raise ValueError('Unknown edge coloring')
        if self.throat_sides < 3: raise ValueError('At least three throat sides required')
        if any(not 0 <= x <= 1 for x in (self.pore_opacity,self.throat_opacity,self.interior_pore_opacity,self.interior_throat_opacity)): raise ValueError('Invalid opacity')
        if len(self.window_size)!=2 or min(self.window_size)<=0: raise ValueError('Invalid window size')
        if self.color_limits is not None and (len(self.color_limits)!=2 or self.color_limits[0]>=self.color_limits[1]): raise ValueError('Invalid color limits')
