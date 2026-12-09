"""Shared reduced notebook display order; saved PNGs, no solver/plot calls."""
from pathlib import Path

REDUCED_PHYSICS_FILENAMES = (
    "01_Model_Geometry_and_Boundary_Conditions.png",
    *(f"{n:02}{style}_{name}.png" for n, name in (
        (2, "Initial_Temperature"), (3, "Dry_H2O_Vapor_Mole_Fraction"),
        (4, "Dry_Relative_Humidity"), (5, "Nucleation_Sites"),
        (6, "Post_Nucleation_Relative_Humidity"), (7, "Initial_Interfacial_Phase_Change_Rate"),
        (8, "Latent_Heat_Temperature_Effect"), (9, "Corrected_Temperature_final"),
        (10, "Relative_Humidity_final"), (11, "Interfacial_Phase_Change_Rate_final"),
    ) for style in "ab"),
    "12a_Liquid_Cluster_State_Pore_Level.png", "12b_Liquid_Cluster_State_Overview.png",
    "12c_Through_Plane_Seed_Distribution.png",
)


def reduced_physics_figure_paths(output_dir):
    """Use canonical case-local paths, without a cap that hides late figures."""
    folder = Path(output_dir)/"physics"
    return [folder/name for name in REDUCED_PHYSICS_FILENAMES if (folder/name).is_file()]


def display_reduced_physics_figures(bundle, *, show_diagnostics=False):
    from IPython.display import display, Image, Markdown
    paths = reduced_physics_figure_paths(bundle["output_dir"])
    if show_diagnostics:
        paths += sorted((Path(bundle["output_dir"])/"diagnostics").glob("D*.png"))
    for path in paths:
        display(Markdown(f"### {path.stem}\n`{path}`"))
        display(Image(filename=str(path), width=1000 if path.name.startswith("12") else None))
    return paths
