"""Structured OpenPNM project package for PEMFC GDL simulations.

Public functions are loaded when requested, so a groove-only or configuration
consumer does not import the global pipeline and legacy routes as a side effect.
"""
from importlib import import_module

_EXPORTS = {
    "load_main_config": ".config",
    "load_groove_config": ".config",
    "build_groove_runtime_config": ".groove_batch",
    "run_groove_design_batch": ".groove_batch",
    "run_groove_analysis": ".groove_bridge",
    "run_main_case": ".pipeline",
    "run_main_cases": ".pipeline",
    "run_main_case_stepwise": ".pipeline",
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
