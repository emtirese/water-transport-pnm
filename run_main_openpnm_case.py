from __future__ import annotations

import argparse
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
    return Path(__file__).resolve().parent / "configs" / "main_simulation_config.json"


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
    parser.add_argument("--config", default=str(default_config_path()), help="Path to the main simulation config JSON.")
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

    bundles = run_main_cases(
        args.config,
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
        if bundle["boundary_conditions"]["heat_flux_w_per_m2"] is not None:
            print(f"q_dot:        {bundle['boundary_conditions']['heat_flux_w_per_m2']:.6e} W/m2")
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
        print(f"D_eff:        {bundle['summary']['effective_diffusivity_m2_per_s']:.6e} m2/s")
        print(f"Saturation:   {bundle['summary']['mean_liquid_saturation']:.4f}")
        print(f"Under-rib:    {bundle['summary']['under_rib_liquid_saturation']:.4f}")
        print(f"Under-chan:   {bundle['summary']['under_channel_liquid_saturation']:.4f}")
        print(f"BC summary:   {bundle['boundary_conditions_summary_path']}")
        print(f"XRM summary:  {bundle['xrm_output_paths']['summary']}")
        op_gen = bundle["diffusion_bundle"].get("operating_point_generation")
        if isinstance(op_gen, dict):
            print(f"Voltage:      {op_gen.get('cell_voltage_v')}")
            print(f"Current dens: {op_gen.get('current_density_a_per_m2'):.2f} A/m2")
            print(f"Vol mode:     {op_gen.get('liquid_volume_mode')}")
            print(f"Phase mode:   {op_gen.get('phase_change_mode')}")
            print(f"Pseudo time:  {op_gen.get('pseudo_time_s'):.4f} s")
            print(f"Gen area:     {op_gen.get('generation_area_m2'):.6e} m2")
            print(f"Water mol:    {op_gen.get('generated_water_mol'):.6e} mol")
            print(f"Water mass:   {op_gen.get('generated_water_kg'):.6e} kg")
            print(f"Water vol:    {op_gen.get('generated_water_volume_m3'):.6e} m3")
            print(f"Excess mol:   {op_gen.get('total_excess_vapor_mol'):.6e} mol")
            print(f"Cond. mol:    {op_gen.get('condensed_water_mol'):.6e} mol")
            print(f"Cond. vol:    {op_gen.get('condensed_water_volume_m3'):.6e} m3")
            print(f"Cond. rate:   {op_gen.get('total_condensation_rate_mol_per_s'):.6e} mol/s")
            print(f"PC mb err:    {op_gen.get('phase_change_mass_balance_error_mol_per_s'):.6e} mol/s")
            print(f"PC iter:      {op_gen.get('phase_change_iterations')}")
            print(f"PC conv.:     {op_gen.get('phase_change_converged')}")
            print(f"PC mb conv.:  {op_gen.get('phase_change_mass_balance_converged')}")
            print(f"PC fld conv.: {op_gen.get('phase_change_field_change_converged')}")
            print(f"Sel. vol:     {op_gen.get('selected_invaded_liquid_volume_m3'):.6e} m3")
            print(f"Vol err:      {op_gen.get('liquid_volume_balance_error_m3'):.6e} m3")
            print(f"Sel pores:    {op_gen.get('selected_pore_count')}")
            print(f"Sel throats:  {op_gen.get('selected_throat_count')}")
            print(f"Sel/all cond: {op_gen.get('selected_to_all_condensation_ratio'):.4f}")
            print(f"Sel in top25: {op_gen.get('fraction_of_selected_pores_in_top25_condensation'):.4f}")
            print(f"Top25 sel.:   {op_gen.get('fraction_of_top25_condensation_pores_selected'):.4f}")
            print(f"Diag. sat:    {op_gen.get('target_saturation_diagnostic'):.4f}")
        if bundle.get("phase_change_iteration_output_paths"):
            print("Phase-change iteration outputs:")
            for name, path in bundle["phase_change_iteration_output_paths"].items():
                print(f"  - {name}: {path}")
        print("Figures:")
        for name, path in bundle["figures"].items():
            print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
