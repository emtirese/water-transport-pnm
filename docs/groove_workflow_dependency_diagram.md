# Groove Workflow Dependency Diagram

```mermaid
flowchart TD
    A["structured_groove_workflow.ipynb"] --> B["openpnm_project/__init__.py"]
    B --> C["openpnm_project/config.py<br/>load_groove_config(...)"]
    B --> D["openpnm_project/groove_bridge.py<br/>run_groove_analysis(...)"]

    A --> E["configs/groove_analysis_config.json"]
    E --> D

    D --> F["bpp_under_rib_groove_openpnm/src/groove_openpnm_case.py<br/>run_benchmark(...)"]

    F --> G["validate_config(...)"]
    F --> H["set_plot_style(...)"]
    F --> I["resolve_output_dir(...)"]
    F --> J["run_angle_sweep(...)"]
    F --> K["write_results_csv(...)"]
    F --> L["plot_results(...)"]
    F --> M["create_time_evolution_gif(...)"]

    J --> N["run_case(beta)"]

    N --> O["build_base_network(...)"]
    N --> P["assign_groove_case(...)"]
    P --> Q["build_transport_masks(...)"]
    Q --> R["groove_pore_mask(...)"]

    N --> S["has_active_path(...)"]
    N --> T["make_water_phase(...)"]
    N --> U["run_invasion(...)<br/>OpenPNM InvasionPercolation"]
    N --> V["breakthrough_metrics(...)"]
    N --> W["compute_connected_path_length(...)"]
    N --> X["estimate_liquid_flow(...)<br/>OpenPNM StokesFlow"]

    L --> Y["plot_under_rib_holdup_proxy(...)"]

    subgraph Geometry
        O
        P
        Q
        R
    end

    subgraph Invasion_And_Transport
        S
        T
        U
        V
        W
        X
    end

    subgraph Outputs
        K
        L
        Y
        M
    end
```

## Call Chain

- Notebook front-end:
  [structured_groove_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_groove_workflow.ipynb)
- Bridge layer:
  [openpnm_project/groove_bridge.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/groove_bridge.py)
- Groove engine:
  [bpp_under_rib_groove_openpnm/src/groove_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/bpp_under_rib_groove_openpnm/src/groove_openpnm_case.py)
- Input config:
  [configs/groove_analysis_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/groove_analysis_config.json)
