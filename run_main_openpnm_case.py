from __future__ import annotations

import argparse
from math import isfinite
from numbers import Real
from pathlib import Path

from openpnm_project import run_main_cases


MODEL_CHOICE_ARG_NAMES = [
    "oxygen_diffusion",
    "water_source",
    "vapor_diffusion",
    "heat_transfer",
    "relative_humidity",
    "condensation_detection",
    "liquid_distribution",
    "electrochemistry",
    "xrm_comparison",
]


def default_config_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "reduced_aghighi_2017_main_config.json"


def _format_optional_number(value, spec, unit="", *, unavailable="N/A") -> str:
    if value is None:
        return unavailable
    if isinstance(value, bool):
        return str(value)
    if not isinstance(value, Real):
        raise TypeError(f"Expected an optional numeric report value, received {value!r}")
    rendered = format(value, spec)
    if unit:
        rendered += f" {unit}"
    return rendered if isfinite(value) else f"{rendered} (non-finite)"


def _print_liquid_diagnostics(bundle: dict) -> None:
    summary = bundle["summary"]
    oxygen_unavailable = "N/A" if summary["oxygen_diagnostic"]["enabled"] else "N/A (O2 diagnostic disabled)"
    diffusivity = _format_optional_number(
        summary.get("effective_diffusivity_m2_per_s"), ".6e", "m2/s", unavailable=oxygen_unavailable
    )
    print(f"D_eff:        {diffusivity}")
    reduced = summary["model_route"]["active_mode"] == "reduced_aghighi_2017"
    if reduced and bundle["final_state"]["water_map_source"] == "reduced_aghighi_2017_placeholder":
        print("Saturation:   not yet evolved in this workflow")
    else:
        for label, key in (
            ("Saturation:", "mean_liquid_saturation"),
            ("Under-rib:", "under_rib_liquid_saturation"),
            ("Under-chan:", "under_channel_liquid_saturation"),
        ):
            print(f"{label:<14}{_format_optional_number(summary.get(key), '.4f')}")
    if reduced:
        vapor = bundle["vapor_bundle"]
        print(f"Vapor phase:  {vapor.get('phase_change_mode', 'N/A')}")
        for label, key in (
            ("Cond. rate:", "total_condensation_rate_mol_per_s"),
            ("Evap. rate:", "total_evaporation_rate_mol_per_s"),
            ("Net PC rate:", "total_liquid_phase_change_rate_mol_per_s"),
            ("Vapor mb err:", "vapor_mass_balance_error_mol_per_s"),
        ):
            print(f"{label:<14}{_format_optional_number(vapor.get(key), '.6e', 'mol/s')}")


def _print_operating_point_generation(op_gen: dict, *, pseudo_time_disabled: bool) -> None:
    def number(label, key, spec, unit="", unavailable="N/A"):
        print(f"{label:<14}{_format_optional_number(op_gen.get(key), spec, unit, unavailable=unavailable)}")

    def status(label, key):
        value = op_gen.get(key)
        print(f"{label:<14}{'N/A' if value is None else value}")

    number("Voltage:", "cell_voltage_v", "", "V")
    number("Current dens:", "current_density_a_per_m2", ".2f", "A/m2")
    skipped = op_gen.get("skipped", False)
    if not skipped:
        status("Vol mode:", "liquid_volume_mode")
        status("Phase mode:", "phase_change_mode")
    number("Pseudo time:", "pseudo_time_s", ".4f", "s",
           unavailable="N/A (legacy pseudo-time disabled)" if pseudo_time_disabled else "N/A")
    if skipped:
        print("Liquid allocation diagnostics: N/A (allocation skipped)")
        return
    number("Gen area:", "generation_area_m2", ".6e", "m2")
    number("Water mol:", "generated_water_mol", ".6e", "mol")
    number("Water mass:", "generated_water_kg", ".6e", "kg")
    number("Water vol:", "generated_water_volume_m3", ".6e", "m3")
    number("Excess mol:", "total_excess_vapor_mol", ".6e", "mol")
    number("Cond. mol:", "condensed_water_mol", ".6e", "mol")
    number("Cond. vol:", "condensed_water_volume_m3", ".6e", "m3")
    number("Cond. rate:", "total_condensation_rate_mol_per_s", ".6e", "mol/s")
    number("PC mb err:", "phase_change_mass_balance_error_mol_per_s", ".6e", "mol/s")
    number("PC iter:", "phase_change_iterations", "")
    status("PC conv.:", "phase_change_converged")
    status("PC mb conv.:", "phase_change_mass_balance_converged")
    status("PC fld conv.:", "phase_change_field_change_converged")
    number("Sel. vol:", "selected_invaded_liquid_volume_m3", ".6e", "m3")
    number("Vol err:", "liquid_volume_balance_error_m3", ".6e", "m3")
    number("Sel pores:", "selected_pore_count", "")
    number("Sel throats:", "selected_throat_count", "")
    number("Sel/all cond:", "selected_to_all_condensation_ratio", ".4f")
    number("Sel in top25:", "fraction_of_selected_pores_in_top25_condensation", ".4f")
    number("Top25 sel.:", "fraction_of_top25_condensation_pores_selected", ".4f")
    number("Diag. sat:", "target_saturation_diagnostic", ".4f")


def _parse_model_choice_overrides(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    overrides: dict[str, dict[str, object]] = {}
    for model_name in MODEL_CHOICE_ARG_NAMES:
        raw_value = getattr(args, model_name, None)
        if raw_value is None:
            continue
        normalized = str(raw_value).strip().lower()
        if normalized in {"true", "false"}:
            if model_name == "xrm_comparison" and normalized == "true":
                overrides[model_name] = {"enabled": True, "mode": "simple_metrics"}
            else:
                overrides[model_name] = {"enabled": normalized == "true"}
        else:
            overrides[model_name] = {"enabled": True, "mode": str(raw_value).strip().lower()}
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the structured OpenPNM main PEMFC GDL case.")
    parser.add_argument("--config", type=Path, default=default_config_path(),
                        help="Simulation config JSON (default: reduced global GDL profile).")
    parser.add_argument(
        "--input-mode",
        choices=["manual", "synthetic_sweep", "experimental_csv"],
        default=None,
        help="Operating-point input mode override.",
    )
    parser.add_argument(
        "--experimental-csv",
        default=None,
        help="Optional CSV path used when --input-mode experimental_csv is selected.",
    )
    parser.add_argument(
        "--xrm-input",
        default=None,
        help="Optional XRM input path used when XRM comparison is enabled.",
    )
    parser.add_argument(
        "--xrm-input-type",
        default=None,
        help="Optional XRM input type override such as 'npy' or 'csv_profile'.",
    )
    for model_name in MODEL_CHOICE_ARG_NAMES:
        parser.add_argument(
            f"--{model_name.replace('_', '-')}",
            dest=model_name,
            default=None,
            help=(
                "Model-choice override. Use 'true' or 'false' to toggle the model, "
                f"or pass a mode string for {model_name}."
            ),
        )
    args = parser.parse_args()
    model_choice_overrides = _parse_model_choice_overrides(args)
    config_path = args.config.resolve()
    print(f"Config:       {config_path}", flush=True)

    bundles = run_main_cases(
        config_path,
        input_mode=args.input_mode,
        experimental_csv_path=args.experimental_csv,
        model_choice_overrides=model_choice_overrides or None,
        xrm_enabled_override=True if getattr(args, "xrm_comparison", None) == "true" else None,
        xrm_input_path_override=args.xrm_input,
        xrm_input_type_override=args.xrm_input_type,
    )
    for bundle in bundles:
        print("\n=== Structured OpenPNM main case ===")
        print(f"Case:         {bundle['config']['project']['case_name']}")
        print(f"Model route:  {bundle['summary']['model_route']['active_mode']}")
        print(f"Input source: {bundle['config'].get('active_operating_point', {}).get('source', 'manual')}")
        print(f"Output dir:   {bundle['output_dir']}")
        print(f"OP input:     {bundle['operating_point_input_path']}")
        print(f"Model cfg:    {bundle['model_choices_path']}")
        print(f"Grid shape:   {bundle['summary']['grid_shape']}")
        print(f"Water mode:   {bundle['summary']['water_source_mode']}")
        print("Models:")
        for model_name, section in bundle["model_choices"].items():
            status = "on" if section["enabled"] else "off"
            print(f"  - {model_name}: {status} ({section['mode']})")
        print(f"T:            {bundle['boundary_conditions']['temperature_k']:.2f} K")
        print(f"p_total:      {bundle['boundary_conditions']['total_pressure_pa']:.2f} Pa")
        print(f"RH cathode:   {bundle['boundary_conditions']['relative_humidity_cathode']:.4f}")
        print(
            "n_dot_H2O:    "
            f"{bundle['boundary_conditions']['water_generation_molar_flux_mol_per_m2_s']:.6e} mol/m2/s"
        )
        print(
            "m_dot_H2O:    "
            f"{bundle['boundary_conditions']['water_generation_mass_flux_kg_per_m2_s']:.6e} kg/m2/s"
        )
        heat_flux = _format_optional_number(bundle["boundary_conditions"].get("heat_flux_w_per_m2"), ".6e", "W/m2")
        print(f"q_dot:        {heat_flux}")
        print(
            "p_H2O,ch:     "
            f"{bundle['boundary_conditions']['channel_water_vapor_partial_pressure_pa']:.2f} Pa"
        )
        print(f"p_O2:         {bundle['boundary_conditions']['oxygen_partial_pressure_pa']:.2f} Pa")
        print(
            "c_O2,ch:      "
            f"{bundle['boundary_conditions']['oxygen_concentration_channel_mol_per_m3']:.6e} mol/m3"
        )
        print(
            "c_H2O,ch:     "
            f"{bundle['boundary_conditions']['water_vapor_concentration_channel_mol_per_m3']:.6e} mol/m3"
        )
        _print_liquid_diagnostics(bundle)
        print(f"BC summary:   {bundle['boundary_conditions_summary_path']}")
        print(f"XRM summary:  {bundle['xrm_output_paths']['summary']}")
        op_gen = bundle["diffusion_bundle"].get("operating_point_generation")
        if op_gen is not None:
            _print_operating_point_generation(
                op_gen, pseudo_time_disabled=not bundle["pseudotime_bundle"]["enabled"]
            )
        if bundle.get("phase_change_iteration_output_paths"):
            print("Phase-change iteration outputs:")
            for name, path in bundle["phase_change_iteration_output_paths"].items():
                print(f"  - {name}: {path}")
        print("Figures:")
        for name, path in bundle["figures"].items():
            print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
