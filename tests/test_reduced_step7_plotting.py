"""Plot-routing coverage for the reduced Aghighi--Gostick Step-7 output."""

from __future__ import annotations

from pathlib import Path
import json
import inspect
import unittest

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import to_rgba

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.plotting.main_figures import (
    DIVERGING_BLUE_WHITE_RED,
    RH_SUPERSATURATED_COLOR,
    SEQUENTIAL_BLUE_RED,
    _add_matched_scalar_colorbar,
    _corrected_eq17_rate_plot_data,
    _discrete_yz_pore_value_cells,
    _plot_pore_network_scalar_yz,
    _relative_humidity_colorbar_mappable,
    _relative_humidity_colorbar_ticks,
    _save_reduced_discrete_b_series,
)
from openpnm_project.plotting.output_routing import reset_plot_output_dirs


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedStep7Plotting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output_root = ROOT / "tmp" / "reduced_step7_plotting_test"
        stale_dir = cls.output_root / "reduced_aghighi_2017_development"
        stale_dir.mkdir(parents=True, exist_ok=True)
        # A normal reduced run must clear stale legacy visualisations.
        (stale_dir / "fig8d_persistent_liquid_clusters_yz.png").write_text("stale", encoding="utf-8")
        (stale_dir / "through_plane_saturation_profile.png").write_text("stale", encoding="utf-8")
        cls.bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={
                "output": {"directory": str(cls.output_root)},
            },
            enable_case_plots=True,
        )
        cls.case_dir = Path(cls.bundle["output_dir"])

    def test_plots_are_routed_to_the_two_canonical_case_folders(self):
        physics = self.case_dir / "physics"
        diagnostics = self.case_dir / "diagnostics"
        self.assertTrue(physics.is_dir())
        self.assertTrue(diagnostics.is_dir())
        expected_physics = {
            "01_Model_Geometry_and_Boundary_Conditions.png",
            "02a_Initial_Temperature.png",
            "02b_Initial_Temperature.png",
            "03a_Dry_H2O_Vapor_Mole_Fraction.png",
            "03b_Dry_H2O_Vapor_Mole_Fraction.png",
            "04a_Dry_Relative_Humidity.png",
            "04b_Dry_Relative_Humidity.png",
            "05a_Nucleation_Sites.png",
            "05b_Nucleation_Sites.png",
            "06a_Post_Nucleation_Relative_Humidity.png",
            "06b_Post_Nucleation_Relative_Humidity.png",
            "07a_Initial_Interfacial_Phase_Change_Rate.png",
            "07b_Initial_Interfacial_Phase_Change_Rate.png",
            "08a_Latent_Heat_Temperature_Effect.png",
            "08b_Latent_Heat_Temperature_Effect.png",
            "09a_Corrected_Temperature_final.png",
            "09b_Corrected_Temperature_final.png",
            "10a_Relative_Humidity_final.png",
            "10b_Relative_Humidity_final.png",
            "11a_Interfacial_Phase_Change_Rate_final.png",
            "11b_Interfacial_Phase_Change_Rate_final.png",
            "12a_Liquid_Cluster_State_Pore_Level.png",
            "12b_Liquid_Cluster_State_Overview.png",
            "12c_Through_Plane_Seed_Distribution.png",
        }
        expected_diagnostics = {
            "D14a_Latent_Heat_Source.png", "D14b_Latent_Heat_Source.png",
            "D01_Vapor_RH_Solver_Validation_YZ.png", "D02_Vapor_Mass_Balance.png",
            "D03_RH_Pre_Post_Equilibrium.png", "D04_Condensation_Model_State_Progression.png",
            "D05_Eq16_Nucleation_Rate_Map.png", "D06_Eq16_vs_Eq17_Rate.png",
            "D07_Through_Plane_Nucleation_Fraction.png", "D08_Condensation_and_Interface_Locations_3D.png",
            "D09_Latent_Heat_Temperature_Effect_3D.png", "D10_Corrected_Temperature_3D_Network.png",
            "D11_Temperature_Distribution_XY.png", "D12_H2O_Vapor_Mole_Fraction_Distribution_XY.png",
            "D13_Relative_Humidity_Distribution_XY.png",
        }
        self.assertEqual({path.name for path in physics.glob("*.png")}, expected_physics)
        self.assertEqual({path.name for path in diagnostics.glob("*.png")}, expected_diagnostics)
        self.assertFalse(list(self.case_dir.glob("*.png")))
        self.assertFalse((physics / "05_Condensation_Model_Response.png").exists())
        self.assertFalse((physics / "06_Condensation_and_Interface_Locations.png").exists())
        self.assertFalse((physics / "02_Initial_Temperature.png").exists())
        self.assertTrue((diagnostics / "D04_Condensation_Model_State_Progression.png").is_file())
        forbidden = {
            "fig8d_persistent_liquid_clusters_yz.png", "selected_liquid_distribution_yz.png",
            "through_plane_saturation_profile.png", "under_rib_vs_under_channel_saturation_summary.png",
            "saturation_vs_pressure.png", "figure_7b_effective_diffusivity_vs_saturation.png",
            "condensation_excess_yz.png", "paper_fig10_bottom_interface_proxy.png",
            "invasion_percolation_progress.gif", "step_invasion_yz.png", "heuristic_rh_yz_diagnostic.png",
        }
        self.assertFalse(any((self.case_dir / name).exists() for name in forbidden))
        self.assertFalse((self.case_dir / "reduced_network_diagnostics_report").exists())
        manifest = self.case_dir / "restored_figure_manifest.json"
        self.assertTrue(manifest.is_file())
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertIn("h2o_mole_fraction_distribution_xy", payload["figures"])
        self.assertIn("temperature_distribution_xy", payload["figures"])
        self.assertIn("relative_humidity_distribution_xy", payload["figures"])
        self.assertIn("condensation_interface_locations", payload["figures"])
        self.assertIn("latent_heat_temperature_effect", payload["figures"])
        self.assertIn("corrected_temperature_distribution", payload["figures"])

    def test_process_sequence_provenance_uses_the_stored_predictor_and_corrected_states(self):
        payload = json.loads((self.case_dir / "restored_figure_manifest.json").read_text(encoding="utf-8"))
        provenance = payload["physics_field_provenance"]
        self.assertEqual(provenance["initial_temperature"], "initial dry-state temperature (T^(0))")
        self.assertEqual(provenance["dry_h2o_vapor_mole_fraction"], "initial dry-state H2O mole fraction (x_H2O,dry^(0))")
        self.assertEqual(provenance["dry_relative_humidity"], "initial dry-state relative humidity (RH_dry^(0))")
        self.assertIn("accepted Eq. 16", provenance["nucleation_sites"])
        self.assertIn("initial equilibrium relative humidity", provenance["post_nucleation_relative_humidity"])
        self.assertIn("initial equilibrium-interface phase-change rate", provenance["initial_interfacial_phase_change_rate"])
        self.assertIn("latent_heat_source_w", provenance["latent_heat_source"])
        self.assertIn("delta_temperature_latent_k", provenance["latent_heat_temperature_effect"])
        self.assertIn("latent_corrected.temperature_k", provenance["corrected_temperature_final"])
        self.assertIn("latent_corrected.relative_humidity", provenance["relative_humidity_final"])
        self.assertIn("latent_corrected.eq17_liquid_phase_change_rate", provenance["interfacial_phase_change_rate_final"])

        states = self.bundle["reduced_diagnostic_states"]
        np.testing.assert_array_equal(
            states["derived_differences"]["delta_temperature_latent_k"],
            states["latent_corrected"]["temperature_k"] - states["saturated_predictor"]["temperature_k"],
        )
        self.assertEqual(states["solver_call_count"], {"heat": 2, "vapor": 3})
        interface = states["saturated_predictor"]["eq17_interface_mask"]
        rate = states["saturated_predictor"]["eq17_liquid_phase_change_rate_mol_per_s"]
        source = states["saturated_predictor"]["latent_heat_source_w"]
        np.testing.assert_array_equal(np.sign(source[interface]), np.sign(rate[interface]))

    def test_b_series_is_postprocessed_from_the_same_stored_fields(self):
        payload = json.loads((self.case_dir / "restored_figure_manifest.json").read_text(encoding="utf-8"))
        ranges = payload["physics_color_ranges"]
        pairs = {
            "initial_temperature_discrete": "initial_temperature",
            "dry_h2o_vapor_mole_fraction_discrete": "dry_h2o_vapor_mole_fraction",
            "dry_relative_humidity_discrete": "dry_relative_humidity",
            "post_nucleation_relative_humidity_discrete": "post_nucleation_relative_humidity",
            "initial_interfacial_phase_change_rate_discrete": "initial_interfacial_phase_change_rate",
            "latent_heat_source_discrete": "latent_heat_source",
            "latent_heat_temperature_effect_discrete": "latent_heat_temperature_effect",
            "corrected_temperature_final_discrete": "corrected_temperature_final",
            "relative_humidity_final_discrete": "relative_humidity_final",
            "interfacial_phase_change_rate_final_discrete": "interfacial_phase_change_rate_final",
        }
        for b_key, a_key in pairs.items():
            self.assertEqual(ranges[b_key]["paired_a_field"], a_key)
            self.assertEqual(ranges[b_key]["display_vmin"], ranges[a_key]["display_vmin"])
            self.assertEqual(ranges[b_key]["display_vmax"], ranges[a_key]["display_vmax"])
            self.assertEqual(ranges[b_key]["representation"], "discrete_pore_value_cells")
            self.assertEqual(ranges[b_key]["interpolation_method"], "none")
            self.assertEqual(ranges[b_key]["smoothing_method"], "none")
            self.assertEqual(ranges[b_key]["renderer"], "matplotlib.axes.Axes.pcolormesh(shading='flat')")
            self.assertEqual(ranges[b_key]["matrix_shape"], [ranges[b_key]["unique_z_count"], ranges[b_key]["unique_y_count"]])
            self.assertTrue(ranges[b_key]["one_cell_per_selected_pore"])
            self.assertEqual(ranges[b_key]["display_y_extent_um"], ranges[a_key]["display_y_extent_um"])
            self.assertEqual(ranges[b_key]["display_z_extent_um"], ranges[a_key]["display_z_extent_um"])
        self.assertEqual(ranges["dry_relative_humidity_discrete"]["relative_humidity_supersaturated_color"], RH_SUPERSATURATED_COLOR)
        self.assertGreater(ranges["initial_interfacial_phase_change_rate_discrete"]["source_pore_count"], 0)

    def test_b_series_is_deterministic_postprocessing_without_field_or_solver_mutation(self):
        payload = json.loads((self.case_dir / "restored_figure_manifest.json").read_text(encoding="utf-8"))
        a_ranges = {
            key: payload["physics_color_ranges"][key]
            for key in (
                "initial_temperature", "dry_h2o_vapor_mole_fraction", "dry_relative_humidity",
                "post_nucleation_relative_humidity", "initial_interfacial_phase_change_rate",
                "latent_heat_source",
                "latent_heat_temperature_effect", "corrected_temperature_final", "relative_humidity_final",
                "interfacial_phase_change_rate_final",
            )
        }
        states = self.bundle["reduced_diagnostic_states"]
        before = {
            state: {name: value.copy() for name, value in fields.items() if isinstance(value, np.ndarray)}
            for state, fields in states.items() if isinstance(fields, dict)
        }
        output_a = self.output_root / "b_series_repeat_a"
        output_b = self.output_root / "b_series_repeat_b"
        _, _, metadata_a = _save_reduced_discrete_b_series(
            self.bundle["diffusion_bundle"], states, output_a, 72, a_ranges
        )
        _, _, metadata_b = _save_reduced_discrete_b_series(
            self.bundle["diffusion_bundle"], states, output_b, 72, a_ranges
        )
        try:
            self.assertEqual(metadata_a, metadata_b)
            self.assertEqual(states["solver_call_count"], {"heat": 2, "vapor": 3})
            for state, fields in before.items():
                for name, values in fields.items():
                    np.testing.assert_array_equal(states[state][name], values)
            interface = states["saturated_predictor"]["eq17_interface_mask"]
            slice_mask = np.asarray(self.bundle["network_bundle"]["meta"]["Ix"], dtype=int) == int(self.bundle["network_bundle"]["meta"]["Nx"]) // 2
            self.assertEqual(
                metadata_a["initial_interfacial_phase_change_rate_discrete"]["source_pore_count"],
                int(np.count_nonzero(slice_mask & interface)),
            )
        finally:
            for path in (output_a, output_b):
                if path.exists():
                    for file in path.glob("*.png"):
                        file.unlink()
                    path.rmdir()

    def test_discrete_b_cells_preserve_each_selected_pore_value_without_averaging(self):
        network = self.bundle["network_bundle"]["network"]
        meta = self.bundle["network_bundle"]["meta"]
        values = self.bundle["reduced_diagnostic_states"]["dry_predictor"]["h2o_mole_fraction"]
        cells = _discrete_yz_pore_value_cells(network, meta, values)
        field = np.asarray(cells["field"].filled(np.nan), dtype=float)
        pore_ids = np.asarray(cells["pore_id_matrix"], dtype=int)
        self.assertEqual(field.shape, (len(cells["z_centers_um"]), len(cells["y_centers_um"])))
        self.assertEqual(field.size, cells["slice_pore_count"])
        self.assertTrue(np.all(pore_ids >= 0))
        np.testing.assert_array_equal(field, values[pore_ids])
        self.assertEqual(len(cells["y_edges_um"]), len(cells["y_centers_um"]) + 1)
        self.assertEqual(len(cells["z_edges_um"]), len(cells["z_centers_um"]) + 1)

    def test_discrete_b_helper_rejects_duplicate_projected_pore_locations(self):
        network = self.bundle["network_bundle"]["network"]
        meta = dict(self.bundle["network_bundle"]["meta"])
        original_ix = np.asarray(meta["Ix"], dtype=int).copy()
        original_nx = int(meta["Nx"])
        try:
            # Deliberately make two x-separated pores appear in the same YZ
            # slice.  The discrete renderer must reject, never average them.
            central = np.flatnonzero(original_ix == original_nx // 2)[0]
            coords = np.asarray(network["pore.coords"], dtype=float)
            same_yz = np.flatnonzero(
                (np.arange(network.Np) != central)
                & np.isclose(coords[:, 1], coords[central, 1])
                & np.isclose(coords[:, 2], coords[central, 2])
            )[0]
            meta["Ix"] = original_ix.copy()
            meta["Ix"][same_yz] = original_nx // 2
            with self.assertRaisesRegex(ValueError, "Duplicate projected y/z"):
                _discrete_yz_pore_value_cells(
                    network, meta, self.bundle["reduced_diagnostic_states"]["dry_predictor"]["temperature_k"]
                )
        finally:
            meta["Ix"] = original_ix

    def test_process_renderer_uses_physical_pore_circles_without_drawn_throats_or_cell_image(self):
        network = self.bundle["network_bundle"]["network"]
        meta = self.bundle["network_bundle"]["meta"]
        values = self.bundle["reduced_diagnostic_states"]["dry_predictor"]["temperature_k"]
        fig, ax = plt.subplots()
        artist, metadata = _plot_pore_network_scalar_yz(
            ax, network, meta, values, cmap=SEQUENTIAL_BLUE_RED, signed=False
        )
        try:
            coords = np.asarray(network["pore.coords"], dtype=float) * 1.0e6
            conns_before = np.asarray(network["throat.conns"], dtype=int).copy()
            conns = np.asarray(network["throat.conns"], dtype=int)
            slice_mask = np.asarray(meta["Ix"], dtype=int) == int(meta["Nx"]) // 2
            throat_mask = np.all(slice_mask[conns], axis=1)
            diameter_um = np.asarray(network["pore.diameter"], dtype=float) * 1.0e6
            self.assertIsInstance(artist, PatchCollection)
            self.assertEqual(len(artist.get_paths()), int(np.count_nonzero(slice_mask)))
            rendered_widths = np.sort(np.asarray([
                np.ptp(path.vertices[:, 0]) for path in artist.get_paths()
            ]))
            np.testing.assert_allclose(rendered_widths, np.sort(diameter_um[slice_mask]), rtol=0.0, atol=1.0e-12)
            np.testing.assert_array_equal(np.asarray(network["throat.conns"], dtype=int), conns_before)
            self.assertEqual(metadata["displayed_pore_count"], int(np.count_nonzero(slice_mask)))
            self.assertEqual(metadata["displayed_throat_count"], int(np.count_nonzero(throat_mask)))
            self.assertEqual(metadata["displayed_pore_diameter_min_um"], float(np.min(diameter_um[slice_mask])))
            self.assertEqual(metadata["displayed_pore_diameter_max_um"], float(np.max(diameter_um[slice_mask])))
            self.assertFalse(ax.images)
            line_collections = [item for item in ax.collections if isinstance(item, LineCollection)]
            self.assertFalse(line_collections)
            self.assertEqual(ax.get_aspect(), 1.0)
        finally:
            plt.close(fig)

    def test_process_colormaps_and_signed_interface_mask_are_entity_faithful(self):
        states = self.bundle["reduced_diagnostic_states"]
        network = self.bundle["network_bundle"]["network"]
        meta = self.bundle["network_bundle"]["meta"]
        rate = states["latent_corrected"]["eq17_liquid_phase_change_rate_mol_per_s"]
        interface = states["latent_corrected"]["eq17_interface_mask"]
        fig, ax = plt.subplots()
        artist, metadata = _plot_pore_network_scalar_yz(
            ax, network, meta, rate, cmap=DIVERGING_BLUE_WHITE_RED, signed=True, colored_pore_mask=interface
        )
        try:
            slice_mask = np.asarray(meta["Ix"], dtype=int) == int(meta["Nx"]) // 2
            selected = rate[slice_mask & interface]
            self.assertEqual(metadata["colored_pore_count"], int(np.count_nonzero(slice_mask & interface)))
            self.assertEqual(metadata["display_vmin"], -metadata["display_vmax"])
            self.assertEqual(metadata["actual_min"], float(np.min(selected)))
            self.assertEqual(metadata["actual_max"], float(np.max(selected)))
            self.assertEqual(artist.get_cmap().name, DIVERGING_BLUE_WHITE_RED.name)
            self.assertEqual(SEQUENTIAL_BLUE_RED(0.0)[2] > SEQUENTIAL_BLUE_RED(0.0)[0], True)
            self.assertEqual(SEQUENTIAL_BLUE_RED(1.0)[0] > SEQUENTIAL_BLUE_RED(1.0)[2], True)
        finally:
            plt.close(fig)

    def test_relative_humidity_piecewise_colors_preserve_full_data_range(self):
        network = self.bundle["network_bundle"]["network"]
        meta = self.bundle["network_bundle"]["meta"]
        rh = self.bundle["reduced_diagnostic_states"]["dry_predictor"]["relative_humidity"].copy()
        original = rh.copy()
        fig, ax = plt.subplots()
        artist, metadata = _plot_pore_network_scalar_yz(
            ax, network, meta, rh, cmap=SEQUENTIAL_BLUE_RED, signed=False,
            relative_humidity_piecewise=True,
        )
        try:
            slice_mask = np.asarray(meta["Ix"], dtype=int) == int(meta["Nx"]) // 2
            below_or_at = slice_mask & (rh <= 1.0)
            above = slice_mask & (rh > 1.0)
            self.assertEqual(metadata["display_vmax"], metadata["actual_max"])
            self.assertEqual(metadata["relative_humidity_transition"], 1.0)
            self.assertEqual(metadata["relative_humidity_supersaturated_color"], RH_SUPERSATURATED_COLOR)
            self.assertGreater(metadata["actual_max"], 1.0)
            np.testing.assert_array_equal(rh, original)
            self.assertEqual(len(artist.get_paths()), int(np.count_nonzero(below_or_at)))
            magenta_collections = [
                item for item in ax.collections if isinstance(item, PatchCollection)
                and len(item.get_paths()) == int(np.count_nonzero(above))
                and np.allclose(item.get_facecolor()[0], to_rgba(RH_SUPERSATURATED_COLOR))
            ]
            self.assertEqual(len(magenta_collections), 1)
            mappable = _relative_humidity_colorbar_mappable(metadata["actual_min"], metadata["actual_max"])
            self.assertEqual(mappable.norm.vmax, metadata["actual_max"])
            color_at_one = mappable.cmap(mappable.norm(1.0))
            color_101 = mappable.cmap(mappable.norm(1.01))
            color_max = mappable.cmap(mappable.norm(metadata["actual_max"]))
            self.assertTrue(np.allclose(color_at_one, SEQUENTIAL_BLUE_RED(1.0)))
            self.assertTrue(np.allclose(color_101, to_rgba(RH_SUPERSATURATED_COLOR)))
            self.assertTrue(np.allclose(color_101, color_max))
            self.assertFalse(np.allclose(
                mappable.cmap(mappable.norm(metadata["actual_min"])), color_at_one
            ))
            ticks = _relative_humidity_colorbar_ticks(
                metadata["actual_min"], metadata["actual_max"], np.array([0.8, 0.9, 1.0, 1.1, 1.2])
            )
            self.assertIn(1.0, ticks)
            self.assertIn(metadata["actual_max"], ticks)
            self.assertFalse(np.any((ticks > 1.0) & (ticks < metadata["actual_max"])))
        finally:
            plt.close(fig)

    def test_non_rh_process_field_retains_its_actual_display_range(self):
        network = self.bundle["network_bundle"]["network"]
        meta = self.bundle["network_bundle"]["meta"]
        temperature = self.bundle["reduced_diagnostic_states"]["dry_predictor"]["temperature_k"]
        fig, ax = plt.subplots()
        _, metadata = _plot_pore_network_scalar_yz(
            ax, network, meta, temperature, cmap=SEQUENTIAL_BLUE_RED, signed=False
        )
        try:
            self.assertEqual(metadata["display_vmax"], metadata["actual_max"])
            self.assertIsNone(metadata["relative_humidity_transition"])
        finally:
            plt.close(fig)

    def test_matched_scalar_colorbar_has_same_height_as_equal_aspect_axes(self):
        network = self.bundle["network_bundle"]["network"]
        meta = self.bundle["network_bundle"]["meta"]
        temperature = self.bundle["reduced_diagnostic_states"]["dry_predictor"]["temperature_k"]
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        fig.subplots_adjust(left=0.10, right=0.88, bottom=0.12, top=0.90)
        artist, _ = _plot_pore_network_scalar_yz(
            ax, network, meta, temperature, cmap=SEQUENTIAL_BLUE_RED, signed=False
        )
        colorbar = _add_matched_scalar_colorbar(fig, ax, artist, "Temperature [K]")
        try:
            fig.canvas.draw()
            axes_box = ax.get_position()
            colorbar_box = colorbar.ax.get_position()
            self.assertAlmostEqual(axes_box.y0, colorbar_box.y0, delta=1.0e-10)
            self.assertAlmostEqual(axes_box.y1, colorbar_box.y1, delta=1.0e-10)
            self.assertAlmostEqual(axes_box.height, colorbar_box.height, delta=1.0e-10)
            self.assertEqual(ax.get_aspect(), 1.0)
            self.assertLess(colorbar_box.width, axes_box.width * 0.03)
            self.assertGreater(colorbar_box.x0 - axes_box.x1, 0.0)
            self.assertLess(colorbar_box.x1, 1.0)
        finally:
            plt.close(fig)

    def test_numbered_process_renderer_has_no_cell_or_interpolation_api(self):
        from openpnm_project.plotting import main_figures

        source = inspect.getsource(main_figures._save_reduced_process_scalar_yz)
        helper_source = inspect.getsource(main_figures._plot_pore_network_scalar_yz)
        for forbidden in ("imshow", "pcolormesh", "contour", "griddata", "interpol"):
            self.assertNotIn(forbidden, source.lower())
            self.assertNotIn(forbidden, helper_source.lower())

    def test_b_series_uses_only_flat_discrete_cells_without_interpolation_or_smoothing(self):
        from openpnm_project.plotting import main_figures

        source = inspect.getsource(main_figures._save_reduced_discrete_b_series).lower()
        helper_source = inspect.getsource(main_figures._discrete_yz_pore_value_cells).lower()
        self.assertIn("pcolormesh", source)
        self.assertIn("shading=\"flat\"", source)
        for forbidden in ("griddata", "ckdtree", "gaussian", "imshow", "average(", "np.mean"):
            self.assertNotIn(forbidden, source)
        self.assertIn("duplicate projected y/z", helper_source)

    def test_standalone_phase_change_rate_uses_final_eq17_field_and_symmetric_range(self):
        rate, vmin, vmax = _corrected_eq17_rate_plot_data(self.bundle["diffusion_bundle"])
        vapor = self.bundle["vapor_bundle"]
        np.testing.assert_array_equal(rate, vapor["pore.liquid_phase_change_rate_mol_per_s"])
        self.assertEqual(vmin, -vmax)
        self.assertEqual(vmax, max(abs(float(np.nanmin(rate))), abs(float(np.nanmax(rate))), 1.0e-30))
        np.testing.assert_array_equal(vapor["pore.condensation_rate_mol_per_s"], np.maximum(rate, 0.0))
        np.testing.assert_array_equal(vapor["pore.evaporation_rate_mol_per_s"], np.maximum(-rate, 0.0))

    def test_stored_dry_rh_and_signed_net_balance_are_used(self):
        fields = np.load(self.case_dir / "diagnostic_fields.npz")
        self.assertIn("pre_nucleation_relative_humidity", fields.files)
        self.assertIn("post_eq17_relative_humidity", fields.files)
        self.assertIn("eq16_nucleation_rate_mol_per_s", fields.files)
        self.assertNotIn("pore_occupancy", fields.files)
        nucleation = self.bundle["reduced_nucleation_bundle"]
        np.testing.assert_allclose(fields["pre_nucleation_relative_humidity"], nucleation["pre_nucleation_relative_humidity"])
        vapor = self.bundle["vapor_bundle"]
        self.assertAlmostEqual(
            float(vapor["generated_water_rate_mol_per_s"])
            - float(vapor["vapor_outlet_rate_mol_per_s"])
            - float(vapor["total_liquid_phase_change_rate_mol_per_s"]),
            float(vapor["vapor_mass_balance_error_mol_per_s"]),
            delta=1.0e-18,
        )

    def test_reduced_development_sweep_plot_defaults_remain_off(self):
        cfg = self.bundle["config"]["plotting"]
        self.assertFalse(cfg["save_voltage_sweep_plot"])
        self.assertFalse(cfg["save_sweep_summary_plots"])
        self.assertFalse(cfg["save_all_case_spatial_plots_in_sweep"])

    def test_plot_reset_only_recreates_the_two_case_local_plot_folders(self):
        case_dir = self.output_root / "plot_routing_reset_case"
        physics = case_dir / "physics"
        diagnostics = case_dir / "diagnostics"
        preserved = case_dir / "result.json"
        # Reset first so this test remains deterministic even after an earlier run.
        reset_plot_output_dirs(case_dir)
        (physics / "stale.png").write_text("stale", encoding="utf-8")
        (diagnostics / "stale.png").write_text("stale", encoding="utf-8")
        preserved.write_text("keep", encoding="utf-8")

        output_dirs = reset_plot_output_dirs(case_dir)

        self.assertEqual(output_dirs["physics"], physics)
        self.assertEqual(output_dirs["diagnostics"], diagnostics)
        self.assertTrue(physics.is_dir())
        self.assertTrue(diagnostics.is_dir())
        self.assertFalse(list(physics.iterdir()))
        self.assertFalse(list(diagnostics.iterdir()))
        self.assertEqual(preserved.read_text(encoding="utf-8"), "keep")
