"""Successor contracts for CLN-B shared-code extraction."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from openpnm_project.steps import phase_state, phase_state_initialization
from openpnm_project.plotting import main_figures, shared_field_style
from openpnm_project import groove_bridge
from openpnm_project.steps.invasion import run_invasion
from openpnm_project.config import load_main_config


class Network(dict):
    Np = 3


class SharedExtraction(unittest.TestCase):
    def test_native_invasion_retains_boundary_and_sequence_contract(self):
        network = op.network.Cubic(shape=[3, 3, 3])
        water = op.phase.Phase(network=network)
        water["throat.entry_pressure"] = np.arange(network.Nt, dtype=float) + 1.0
        coords = network["pore.coords"][:, 2]
        bottom = np.flatnonzero(coords == coords.min())
        top = np.flatnonzero(coords == coords.max())
        result = run_invasion({"network": network, "water": water,
                               "meta": {"bottom_face": bottom, "top_channel": top}})
        sequence = np.asarray(result["invasion"]["throat.invasion_sequence"])
        invaded = sequence >= 0
        self.assertEqual(result["ip_seed_count"], len(bottom))
        self.assertEqual(result["ip_sequence_source"], "openpnm_invasion_percolation")
        self.assertEqual(result["ip_valid_invaded_throat_count"], int(np.count_nonzero(invaded)))
        self.assertGreater(result["ip_valid_invaded_throat_count"], 0)
        self.assertEqual(result["sample_pressure_pa"], float(np.median(water["throat.entry_pressure"][invaded])))

    def test_profiles_share_operating_points(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        development = load_main_config(root / "main_simulation_development_config.json")
        physical = load_main_config(root / "main_simulation_physical_config.json")
        for key in ("manual_operating_point", "operating_point"):
            self.assertEqual(development[key], physical[key], key)

    def test_retired_b2_generators_refuse_before_output_creation(self):
        from openpnm_project.plotting.condensation_validation import (
            run_three_case_B2_phase_change_validation_from_base_config,
            run_three_case_B2_phase_change_model_comparison_from_base_config,
        )
        from openpnm_project.plotting.validation_suite import run_model_comparison_by_name
        from openpnm_project.plotting import validation_suite
        calls = (
            lambda: run_three_case_B2_phase_change_validation_from_base_config("missing.json"),
            lambda: run_three_case_B2_phase_change_model_comparison_from_base_config("missing.json"),
            lambda: run_model_comparison_by_name("internal_B2_three_case", base_config_path="missing.json"),
        )
        with patch.object(Path, "mkdir", side_effect=AssertionError("unexpected output write")):
            for call in calls:
                with self.assertRaisesRegex(RuntimeError, "retired"):
                    call()
            with patch.object(validation_suite, "MODEL_COMPARISON_ROOT", Path("missing-clnb-evidence")), \
                 patch.object(validation_suite, "_cleanup_recursive_tmp_outputs", side_effect=AssertionError("unexpected cleanup")):
                with self.assertRaisesRegex(RuntimeError, "retired"):
                    validation_suite._ensure_internal_validation_core(Path("missing.json"), False, False)

    def test_retired_modules_absent_and_groove_guards_still_work(self):
        code = """
import importlib.util, sys
names = ('global_pseudotime', 'cluster_events', 'cluster_state', 'reversible_clusters', 'interfacial_phase_change')
full = ['openpnm_project.steps.' + name for name in names]
assert all(importlib.util.find_spec(name) is None for name in full)
import openpnm_project.pipeline
from openpnm_project.diagnostics import bpp_microgroove_g2b as b, bpp_microgroove_g2c as c, bpp_microgroove_g2d as d, bpp_microgroove_ip_diagnostic as ip
for guard in (b.vapor_only, c.thermal_only, d.dry_only, ip.monitor_forbidden_calls):
    counts = {}
    with guard(counts):
        assert all(name not in sys.modules for name in full)
    assert counts and all(value == 0 for value in counts.values())
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)



    def test_shared_plot_import_does_not_load_global_or_standalone_routes(self):
        code = """
import sys
import openpnm_project.plotting.shared_field_style
assert 'openpnm_project.pipeline' not in sys.modules
assert 'openpnm_project.plotting.main_figures' not in sys.modules
assert 'openpnm_project.groove_bridge' not in sys.modules
from openpnm_project import run_main_case, run_groove_analysis, load_main_config
from openpnm_project.plotting import generate_main_figures, plot_reduced_network_diagnostics
assert all(callable(item) for item in (run_main_case, run_groove_analysis, load_main_config,
                                       generate_main_figures, plot_reduced_network_diagnostics))
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)

    def test_groove_bridge_isolates_each_runtime_config(self):
        class FakeEngine:
            def __init__(self):
                self.configs = []

            def run_benchmark(self, path):
                self.configs.append(json.loads(path.read_text(encoding="utf-8")))
                return {"output_dir": self.configs[-1]["output"]["directory"]}

        engine = FakeEngine()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "bpp_under_rib_groove_openpnm" / "src").mkdir(parents=True)
            config = {"project": {"description": "screen"}, "network": {}, "fluid": {},
                      "background": {}, "groove": {}, "model": {}, "transport_constraints": {},
                      "output": {"directory": str(root / "results")}}
            with patch.object(groove_bridge, "load_groove_config", return_value=config), \
                 patch.object(groove_bridge, "_resolve_project_root", return_value=root), \
                 patch.object(groove_bridge.importlib, "import_module", return_value=engine):
                first = groove_bridge.run_groove_analysis(root / "config.json")
                second = groove_bridge.run_groove_analysis(root / "config.json")
            self.assertNotEqual(first["bridge_path"], second["bridge_path"])
            self.assertTrue(first["bridge_path"].is_file())
            self.assertTrue(second["bridge_path"].is_file())
            self.assertEqual(engine.configs[0], engine.configs[1])
            self.assertEqual(engine.configs[0]["output"]["directory"], str(root / "results"))

    def test_initializer_matches_archived_source_for_both_modes(self):
        path = (Path(__file__).resolve().parents[1] / "archive/cln_b/openpnm_project/steps/phase_state.py")
        spec = importlib.util.spec_from_file_location("openpnm_project.steps._archived_phase_state", path)
        archived = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archived)
        network = Network({"pore.volume": np.array([1., 2., 3.]),
                           "pore.diameter": np.array([2., 1., 3.]),
                           "throat.conns": np.array([[0, 1], [1, 2]])})
        rh = {"pore_relative_humidity": np.array([1.03, 1.04, .9])}
        for enabled in (False, True):
            config = {"phase_state": {"enabled": enabled, "max_seed_count": 1}}
            old = archived.initialize_phase_state(config, {"network": network}, rh)
            new = phase_state_initialization.initialize_phase_state(config, {"network": network}, rh)
            self.assertEqual(old.keys(), new.keys())
            for key in old:
                if isinstance(old[key], np.ndarray):
                    np.testing.assert_array_equal(old[key], new[key], err_msg=key)
                else:
                    self.assertEqual(old[key], new[key], key)
        self.assertIs(phase_state.initialize_phase_state, phase_state_initialization.initialize_phase_state)

    def test_plotting_compatibility_and_physical_pore_geometry(self):
        self.assertIs(main_figures._add_physical_pore_circles, shared_field_style._add_physical_pore_circles)
        self.assertIs(main_figures._relative_humidity_colorbar_mappable, shared_field_style._relative_humidity_colorbar_mappable)
        figure, axis = plt.subplots()
        try:
            coords = np.array([[0., 2., 3.], [0., 7., 8.]])
            circles = shared_field_style._add_physical_pore_circles(
                axis, coords, np.array([4., 6.]), np.array([True, False]), values=np.array([.8, 1.1]))
            self.assertEqual(len(circles.get_paths()), 1)
            np.testing.assert_array_equal(circles.get_array(), [.8])
            bounds = circles.get_paths()[0].get_extents().bounds
            np.testing.assert_allclose(bounds, [0., 1., 4., 4.])
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
