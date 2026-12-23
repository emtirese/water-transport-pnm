"""High-level figure generation for the structured OpenPNM workflow."""
from importlib import import_module

_EXPORTS = {
    "generate_main_figures": ".main_figures",
    "generate_reduced_predictor_corrector_figure": ".reduced_predictor_corrector",
    "prepare_reduced_predictor_corrector_data": ".reduced_predictor_corrector",
    "project_reduced_fields_yz": ".reduced_predictor_corrector",
    "plot_reduced_diagnostic_profiles": ".reduced_diagnostic_profiles",
    "prepare_reduced_diagnostic_profiles": ".reduced_diagnostic_profiles",
    "plot_reduced_parameter_diagnostics": ".reduced_parameter_diagnostics",
    "prepare_reduced_parameter_diagnostics": ".reduced_parameter_diagnostics",
    "plot_reduced_network_diagnostics": ".reduced_network_diagnostics",
    "prepare_reduced_network_diagnostics": ".reduced_network_diagnostics",
    "run_three_case_B2_phase_change_validation": ".condensation_validation",
    "run_three_case_B2_phase_change_validation_from_base_config": ".condensation_validation",
    "run_three_case_B2_phase_change_model_comparison_from_base_config": ".condensation_validation",
    "run_three_case_condensation_validation_comparison": ".condensation_validation",
    "run_two_case_B2_comparison": ".condensation_validation",
    "write_openpnm_api_audit": ".condensation_validation",
    "write_plot_inventory": ".condensation_validation",
    "write_existing_three_case_B2_model_comparison_summary": ".condensation_validation",
    "run_three_case_vapor_validation_comparison": ".vapor_validation",
    "run_model_comparison_by_name": ".validation_suite",
    "run_validation_by_name": ".validation_suite",
    "run_validation_suite": ".validation_suite",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
