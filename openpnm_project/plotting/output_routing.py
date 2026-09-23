"""Centralized, case-local destinations for normal workflow plot outputs."""

from __future__ import annotations

from pathlib import Path
import shutil


def get_plot_output_dirs(case_output_dir: str | Path) -> dict[str, Path]:
    """Return the two canonical plot folders for one case, creating both."""
    case_dir = Path(case_output_dir)
    directories = {"physics": case_dir / "physics", "diagnostics": case_dir / "diagnostics"}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def reset_plot_output_dirs(case_output_dir: str | Path) -> dict[str, Path]:
    """Safely recreate only the two case-local plot folders."""
    case_dir = Path(case_output_dir).resolve()
    directories = {"physics": case_dir / "physics", "diagnostics": case_dir / "diagnostics"}
    for directory in directories.values():
        resolved = directory.resolve()
        if resolved.parent != case_dir or resolved.name not in {"physics", "diagnostics"}:
            raise ValueError("Refusing to remove a plot directory outside the current case output")
        if resolved.exists():
            shutil.rmtree(resolved)
        resolved.mkdir(parents=True, exist_ok=True)
    return directories
