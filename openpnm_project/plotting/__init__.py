"""High-level figure generation for the structured OpenPNM workflow."""

from .main_figures import generate_main_figures
from .reduced_predictor_corrector import generate_reduced_predictor_corrector_figure, prepare_reduced_predictor_corrector_data, project_reduced_fields_yz
from .reduced_diagnostic_profiles import plot_reduced_diagnostic_profiles, prepare_reduced_diagnostic_profiles
from .reduced_parameter_diagnostics import plot_reduced_parameter_diagnostics, prepare_reduced_parameter_diagnostics
from .reduced_network_diagnostics import plot_reduced_network_diagnostics, prepare_reduced_network_diagnostics
from .condensation_validation import (
    run_three_case_B2_phase_change_validation,
    run_three_case_B2_phase_change_validation_from_base_config,
    run_three_case_B2_phase_change_model_comparison_from_base_config,
    run_three_case_condensation_validation_comparison,
    run_two_case_B2_comparison,
    write_openpnm_api_audit,
    write_plot_inventory,
    write_existing_three_case_B2_model_comparison_summary,
)
from .vapor_validation import run_three_case_vapor_validation_comparison
from .validation_suite import run_model_comparison_by_name, run_validation_by_name, run_validation_suite

__all__ = [
    "generate_main_figures",
    "generate_reduced_predictor_corrector_figure",
    "prepare_reduced_predictor_corrector_data",
    "project_reduced_fields_yz",
    "prepare_reduced_diagnostic_profiles",
    "plot_reduced_diagnostic_profiles",
    "prepare_reduced_parameter_diagnostics",
    "plot_reduced_parameter_diagnostics",
    "prepare_reduced_network_diagnostics",
    "plot_reduced_network_diagnostics",
    "run_three_case_B2_phase_change_validation",
    "run_three_case_B2_phase_change_validation_from_base_config",
    "run_three_case_B2_phase_change_model_comparison_from_base_config",
    "run_three_case_condensation_validation_comparison",
    "run_two_case_B2_comparison",
    "write_openpnm_api_audit",
    "write_plot_inventory",
    "write_existing_three_case_B2_model_comparison_summary",
    "run_three_case_vapor_validation_comparison",
    "run_model_comparison_by_name",
    "run_validation_by_name",
    "run_validation_suite",
]
