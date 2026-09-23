"""Geometry-only coverage for the structured grid and future XRM interface."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np
import openpnm as op

from openpnm_project.config import load_main_config
from openpnm_project.geometry import (
    build_geometry,
    directional_effective_conductivity,
    resolve_structured_geometry,
    xrm_connection_geometry,
)
from openpnm_project.steps.heat_transfer import _effective_lattice_thermal_conductance
from openpnm_project.steps.network_creation import create_network
from openpnm_project.steps.numerical_setup import numerical_setup
from openpnm_project.pipeline import run_main_case_stepwise


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"
_SETTINGS = {
    "effective_thermal_conductivity_in_plane_w_per_m_k": 10.0,
    "effective_thermal_conductivity_through_plane_w_per_m_k": 0.8,
}


class TestNetworkGeometry(unittest.TestCase):
    def setUp(self):
        self.config = load_main_config(CONFIG)
        self.geometry = build_geometry(self.config)

    def test_reference_structured_geometry_derives_existing_spacing_and_domain(self):
        resolved = resolve_structured_geometry(self.config, self.geometry)
        self.assertEqual((resolved["nx"], resolved["ny"], resolved["nz"]), (30, 30, 8))
        np.testing.assert_allclose([resolved["dx_m"], resolved["dy_m"], resolved["dz_m"]], [40e-6] * 3)
        np.testing.assert_allclose([resolved["lx_m"], resolved["ly_m"], resolved["lz_m"]], [1.2e-3, 1.2e-3, 0.32e-3])

    def test_changed_resolution_updates_spacing_and_preserves_dimension_closure(self):
        config = deepcopy(self.config)
        config["network"].update({"nx": 60, "ny": 20, "nz": 16})
        resolved = resolve_structured_geometry(config, self.geometry)
        np.testing.assert_allclose([resolved["dx_m"], resolved["dy_m"], resolved["dz_m"]], [20e-6, 60e-6, 20e-6])
        for axis in ("x", "y", "z"):
            self.assertAlmostEqual(resolved[f"n{axis}"] * resolved[f"d{axis}_m"], resolved[f"l{axis}_m"], places=18)

    def test_network_uses_resolved_spacing_and_preserves_reference_labels(self):
        setup = numerical_setup(self.config, self.geometry)
        bundle = create_network(self.config, self.geometry, setup)
        pn, meta = bundle["network"], bundle["meta"]
        self.assertEqual((pn.Np, pn.Nt), (7200, 20220))
        self.assertEqual((len(meta["bottom_face"]), len(meta["top_rib"]), len(meta["top_channel"])), (900, 360, 540))
        np.testing.assert_allclose(meta["resolved_geometry"]["dx_m"], 40e-6)

    def test_structured_thermal_conductance_and_anisotropy(self):
        pn = op.network.Cubic(shape=[2, 2, 2], spacing=[40e-6] * 3, connectivity=6)
        resolved = {"geometry_mode": "structured_cubic", "dx_m": 40e-6, "dy_m": 40e-6, "dz_m": 40e-6}
        g = _effective_lattice_thermal_conductance(pn, _SETTINGS, geometry_mode="structured_cubic", resolved_geometry=resolved)
        conns, coords = pn["throat.conns"], pn["pore.coords"]
        axis = np.argmax(np.abs(coords[conns[:, 1]] - coords[conns[:, 0]]), axis=1)
        np.testing.assert_allclose(g[axis == 0], 4.0e-4)
        np.testing.assert_allclose(g[axis == 1], 4.0e-4)
        np.testing.assert_allclose(g[axis == 2], 3.2e-5)
        self.assertAlmostEqual(float(g[axis == 0][0] / g[axis == 2][0]), 12.5)

    def test_xrm_connection_geometry_and_directional_conductivity(self):
        coords = np.asarray([[0., 0., 0.], [3., 4., 0.], [3., 4., 12.]])
        lengths, unit = xrm_connection_geometry(coords, np.asarray([[0, 1], [1, 2]]))
        np.testing.assert_allclose(lengths, [5.0, 12.0])
        np.testing.assert_allclose(unit, [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
        k = directional_effective_conductivity(np.vstack([np.eye(3), [[1 / np.sqrt(2), 1 / np.sqrt(2), 0.0]]]), 10.0, 4.0, 0.8)
        np.testing.assert_allclose(k, [10.0, 4.0, 0.8, 7.0])

    def test_xrm_without_effective_interface_area_fails_intentionally(self):
        pn = op.network.Cubic(shape=[2, 2, 2], spacing=1.0, connectivity=6)
        with self.assertRaisesRegex(ValueError, "requires an effective connection/interface area"):
            _effective_lattice_thermal_conductance(pn, _SETTINGS, geometry_mode="xrm", resolved_geometry={"geometry_mode": "xrm"})

    def test_reduced_reference_fields_match_geometry_and_latent_corrector_regression(self):
        """The derived 40-um grid retains the deterministic reduced reference fields."""
        expected = json.loads((ROOT / "tests" / "reduced_geometry_reference_regression.json").read_text(encoding="utf-8"))
        bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_geometry_regression")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        network, meta = bundle["network_bundle"]["network"], bundle["case_bundle"]["meta"]
        heat, vapor, rh, nucleation = (
            bundle["heat_bundle"], bundle["vapor_bundle"], bundle["relative_humidity_bundle"], bundle["reduced_nucleation_bundle"]
        )
        self.assertEqual((network.Np, network.Nt), (expected["Np"], expected["Nt"]))
        self.assertEqual([len(meta[name]) for name in ("bottom_face", "top_rib", "top_channel")], expected["labels"])
        actual = {
            "temperature_min_k": np.min(heat["pore_temperature_k"]), "temperature_max_k": np.max(heat["pore_temperature_k"]),
            "vapor_xb_min": np.min(vapor["pore.stagnant_gas_log_mole_fraction"]), "vapor_xb_max": np.max(vapor["pore.stagnant_gas_log_mole_fraction"]),
            "rh_min": np.min(rh["pore_relative_humidity"]), "rh_max": np.max(rh["pore_relative_humidity"]),
            "eq16_rate_max": np.max(nucleation["pore.eq16_nucleation_rate_change_mol_per_s"]),
            "eq17_rate_min": np.min(vapor["pore.liquid_phase_change_rate_mol_per_s"]), "eq17_rate_max": np.max(vapor["pore.liquid_phase_change_rate_mol_per_s"]),
        }
        for key, value in actual.items():
            self.assertTrue(np.isclose(value, expected[key], rtol=1e-10, atol=1e-18), f"{key}: {value} != {expected[key]}")
