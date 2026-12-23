"""Shared pore rendering and relative-humidity color scales."""
from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle

# Common reduced-process convention: blue is low and red is high.  The
# diverging counterpart has an explicit white zero, for signed pore fields.
SEQUENTIAL_BLUE_RED = LinearSegmentedColormap.from_list(
    "reduced_sequential_blue_red", ["#1a4f9f", "#5f9fe0", "#e6aa87", "#b21f2d"]
)
DIVERGING_BLUE_WHITE_RED = LinearSegmentedColormap.from_list(
    "reduced_diverging_blue_white_red", ["#1a4f9f", "#79aee3", "#f7f7f7", "#e69a78", "#b21f2d"]
)
RH_SUPERSATURATED_COLOR = "#ff00ff"
RH_SUPERSATURATION_MAX = 1.35
RH_SUPERSATURATION_GRADIENT = LinearSegmentedColormap.from_list(
    "rh_supersaturation_pink_magenta", ["#ffe4f2", "#f5a5d9", "#df56ba", "#ab168e", "#5a0049"], N=4096
)


class _RelativeHumidityPiecewiseColormap(Colormap):
    """Retain the existing below-unity map and grade supersaturation."""

    def __init__(self, transition: float) -> None:
        super().__init__("relative_humidity_blue_red_magenta", N=256)
        self.transition = float(transition)

    def __call__(self, X: Any, alpha: float | None = None, bytes: bool = False) -> Any:
        values = np.ma.asarray(X)
        scaled = np.clip(np.asarray(values, dtype=float) / self.transition, 0.0, 1.0)
        rgba = np.array(SEQUENTIAL_BLUE_RED(scaled, alpha=alpha, bytes=bytes), copy=True)
        supersaturated = np.asarray(values, dtype=float) > self.transition
        gradient_position = (np.asarray(values, dtype=float) - self.transition) / (1.0 - self.transition)
        gradient = RH_SUPERSATURATION_GRADIENT(np.clip(gradient_position, 0, 1), alpha=alpha, bytes=bytes)
        rgba = np.where(np.expand_dims(supersaturated, -1), gradient, rgba)
        return rgba


def _relative_humidity_colorbar_mappable(vmin: float, vmax: float) -> ScalarMappable:
    """Preserve the sub-saturation scale; show 1–1.35 with a graded band."""
    if vmax <= 1.0:
        return ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=SEQUENTIAL_BLUE_RED)
    vmin = min(vmin, 1.0 - 1e-9)
    upper = RH_SUPERSATURATION_MAX
    transition = (1.0 - vmin) / (upper - vmin)
    return ScalarMappable(
        norm=Normalize(vmin=vmin, vmax=upper, clip=False),
        cmap=_RelativeHumidityPiecewiseColormap(transition),
    )


def _relative_humidity_colorbar_ticks(vmin: float, vmax: float, default_ticks: np.ndarray) -> np.ndarray:
    """Keep continuous-range ticks through RH=1 and one true upper endpoint."""
    ticks = np.asarray(default_ticks, dtype=float)
    ticks = ticks[(ticks >= vmin) & (ticks <= 1.0)]
    return np.unique(np.r_[ticks, 1.0, 1.1, 1.2, 1.3, RH_SUPERSATURATION_MAX]) if vmax > 1 else ticks



def _modeled_pore_diameters_um(network: Any) -> np.ndarray:
    """Return the network's modeled pore diameter in the plotted coordinate unit.

    ``pore.diameter`` is retained exactly as defined by the network model; it
    may be an equivalent diameter rather than an ideal geometric sphere.  The
    display uses that modeled physical diameter without reinterpretation.
    """
    if "pore.diameter" not in network:
        raise ValueError("Physical pore rendering requires the network property 'pore.diameter'")
    diameter_um = np.asarray(network["pore.diameter"], dtype=float) * 1.0e6
    if diameter_um.shape != (network.Np,) or not np.all(np.isfinite(diameter_um)) or np.any(diameter_um <= 0.0):
        raise ValueError("pore.diameter must contain one positive finite modeled diameter per pore")
    return diameter_um


def _add_physical_pore_circles(
    ax: plt.Axes,
    coords_um: np.ndarray,
    diameter_um: np.ndarray,
    mask: np.ndarray,
    *,
    values: np.ndarray | None = None,
    cmap: Any | None = None,
    norm: Normalize | None = None,
    facecolor: str | None = None,
    edgecolor: str = "#232323",
    alpha: float = 1.0,
    zorder: int = 3,
) -> PatchCollection:
    """Add physical pore circles whose radii are in YZ data coordinates."""
    selected = np.flatnonzero(mask)
    patches = [Circle((coords_um[index, 1], coords_um[index, 2]), radius=diameter_um[index] / 2.0) for index in selected]
    collection = PatchCollection(patches, match_original=False, edgecolor=edgecolor, linewidth=0.28, alpha=alpha, zorder=zorder)
    if values is None:
        collection.set_facecolor(facecolor or "#d5d5d5")
    else:
        collection.set_cmap(cmap)
        collection.set_norm(norm)
        collection.set_array(np.asarray(values, dtype=float)[selected])
    ax.add_collection(collection)
    return collection

