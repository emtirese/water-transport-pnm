"""Authoritative geometric quantities for structured and future XRM networks.

Gas-pore/throat radii remain vapor-conduit quantities.  The dimensions here
describe the effective thermal control volume and are deliberately separate.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def resolve_structured_geometry(config: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    """Resolve the one supported structured-grid input representation.

    The existing model convention is cell-centred: ``N * d == L`` (not
    ``(N - 1) * d == L``).  Consequently spacing is never inferred from the
    randomized gas-pore diameters.
    """
    network = config["network"]
    mode = str(network.get("geometry_mode", "structured_cubic")).strip().lower()
    if mode != "structured_cubic":
        if mode == "xrm":
            raise NotImplementedError(
                "geometry_mode='xrm' reserves the imported-network route; XRM network loading is not implemented yet."
            )
        raise ValueError("network.geometry_mode must be 'structured_cubic' or 'xrm'")
    try:
        nx, ny, nz = (int(network[name]) for name in ("nx", "ny", "nz"))
    except KeyError as error:
        raise KeyError("structured_cubic geometry requires network.nx, network.ny, and network.nz") from error
    if min(nx, ny, nz) <= 0:
        raise ValueError("structured_cubic network resolution must be positive in every direction")
    lx = float(geometry["channel_length_m"])
    ly = float(geometry["channel_width_m"]) + float(geometry["rib_width_m"])
    lz = float(geometry["gdl_thickness_m"])
    if min(lx, ly, lz) <= 0.0:
        raise ValueError("structured_cubic physical domain dimensions must be positive")
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    return {
        "geometry_mode": mode,
        "nx": nx, "ny": ny, "nz": nz,
        "dx_m": dx, "dy_m": dy, "dz_m": dz,
        "lx_m": lx, "ly_m": ly, "lz_m": lz,
    }


def xrm_connection_geometry(coords: np.ndarray, conns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return physical connection lengths and unit vectors for an XRM network."""
    xyz = np.asarray(coords, dtype=float)
    ij = np.asarray(conns, dtype=int)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or ij.ndim != 2 or ij.shape[1] != 2:
        raise ValueError("XRM connection geometry requires coords [Np, 3] and conns [Nt, 2]")
    if not np.all(np.isfinite(xyz)):
        raise ValueError("XRM pore coordinates must be finite")
    delta = xyz[ij[:, 1]] - xyz[ij[:, 0]]
    length = np.linalg.norm(delta, axis=1)
    if not np.all(np.isfinite(length)) or np.any(length <= 0.0):
        raise ValueError("XRM network contains a non-finite or zero-length pore connection")
    return length, delta / length[:, None]


def directional_effective_conductivity(unit_vectors: np.ndarray, kx: float, ky: float, kz: float) -> np.ndarray:
    """Evaluate ``n.T K n`` for the currently diagonal effective tensor."""
    unit = np.asarray(unit_vectors, dtype=float)
    k = np.asarray([kx, ky, kz], dtype=float)
    if unit.ndim != 2 or unit.shape[1] != 3 or not np.all(np.isfinite(unit)) or np.any(k <= 0.0):
        raise ValueError("Directional conductivity requires finite [Nt, 3] unit vectors and positive kx, ky, kz")
    if not np.allclose(np.linalg.norm(unit, axis=1), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("Directional conductivity requires normalized connection vectors")
    return np.sum(unit * unit * k[None, :], axis=1)
