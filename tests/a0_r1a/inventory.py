"""Reproduce the architecture tables and resolve every source anchor locally."""
import ast
from collections import Counter
import csv
import inspect
from pathlib import Path

import openpnm as op

from gate import OUT,ROOT

N = "reuse native unchanged"
P = "retain verified project code"
A = "thin adapter candidate"
O = "project event orchestration required"
U = "unresolved physics"
D = "deferred"

API = {
    "Network":op.network.Network,"Phase":op.phase.Phase,"neighbors":op.network.Network.find_neighbor_throats,
    "saturation":op.models.phase.vapor_pressure.liquid_pure_antoine,
    "regenerate":op.phase.Phase.regenerate_models,
    "lengths":op.models.geometry.conduit_lengths.spheres_and_cylinders,
    "FD":op.algorithms.FickianDiffusion,"run":op.algorithms.FickianDiffusion.run,
    "value BC":op.algorithms.FickianDiffusion.set_value_BC,"rate BC":op.algorithms.FickianDiffusion.set_rate_BC,
    "clear BC":op.algorithms.FickianDiffusion.clear_value_BCs,"rate":op.algorithms.FickianDiffusion.rate,
    "Washburn":op.models.physics.capillary_pressure.washburn,"IP":op.algorithms.InvasionPercolation.run,
    "inlet":op.algorithms.InvasionPercolation.set_inlet_BC,"clusters":op.topotools.find_clusters,
    "Fourier":op.algorithms.FourierConduction,
}

# Stable rows are split at the native/project and physical/transaction boundaries.
# Source symbols are checked against the actual installed/local source at export.
ROWS = (
("R1a-01","OpenPNM network and phase containers","project","diagnostics/reduced_capillary:load_saved_physical_case","initial_timing_inputs → reference_session","Network,Phase","ordered coords [Np,3] m; conns [Nt,2] IDs → one network and project; Step 9a archives copied","fixture or archive loader allocates network; later solver creates a short-lived phase","Native containers; project owner IDs differ from OpenPNM project IDs","P01","Production startup constructs phases; signed replay builds a disposable shared network","native",N,"R1b topology identity"),
("R1a-02","Route A coordinates and boundary labels","project","steps/network_creation:label_structured_network","load_saved_physical_case → initial_timing_inputs","neighbors","grid, z masks and rib/channel mapping → top/bottom/channel pore IDs","project labels network; replay derives labels from exact saved coordinates","Native query only","P01","Explicit reservoir and contact-side masks are project semantics","source+runtime",P,"R1b boundary contract"),
("R1a-03","Liquid capacity convention","project","steps/reduced_physical_liquid_state:audit_void_capacities","build_physical_liquid_state → build_evolution_state","none","geometry [Np,Nt] and volume convention → pore/throat capacities m3","initial state writer; continuation reuses capacities","Native properties can store volumes; overlap audit and project convention are independent","V07,V08","Analytical fixtures use prescribed capacities; do not infer them from drawn pore sizes","source+runtime",P,"R1b frozen geometry"),
("R1a-04","Global reference input bridge","project","diagnostics/reduced_step12a:initial_timing_inputs","reference_session","Network","accepted NPZ/JSON, config, boundary areas → solver input arrays and fixed T [Np] K","reopens accepted exports on a disposable project; closes it after session","No archive policy in native OpenPNM","P01","Standalone diagnostic currently crosses a file boundary; reusable mapping is the integration opportunity","source+runtime",A,"R1b in-memory reference mapping"),
("R1a-05","Antoine saturation pressure","16–17","steps/reduced_saturation_pressure:ensure_reduced_antoine_saturation_pressure","property sync and nucleation detector in predictor/corrector","saturation,regenerate","water phase T [Np] K → p_sat [Np] Pa","OpenPNM Water model regenerates property; Level A reads archived saturation X_B","Native property math and model regeneration","P01,V05","Do not use synthetic saturation potentials as temperature validation","source+runtime",N,"R1b property dependencies"),
("R1a-06","Temperature and gas properties refresh","1–3","steps/vapor_diffusion:_sync_reduced_h2o_properties_with_fourier_temperature","reduced solve_vapor_diffusion startup/thermal corrector","regenerate","Fourier T [Np] K, gas state → diffusivity and cD m-scaled property arrays","sets air temperature and regenerates affected models","Native model dependency support","P01 report source","Signed Level A holds corrected T fixed; no event thermal solve","source+runtime regeneration fixture",A,"R1b version pinning"),
("R1a-07","Segment geometry","2–3","steps/vapor_diffusion:_apply_reduced_stagnant_film_conductance_model","reduced vapor property selection","lengths","diameters and center geometry m → conduit lengths [Nt,3] m","network model writes lengths before solve; selected conductance consumes them","Native geometry lengths unchanged","V01","Only the lengths are native in paper mode","source+runtime",N,"R1b geometry dependency"),
("R1a-08","Paper stagnant-film conductance","2–3","steps/vapor_diffusion:paper_eq2_segment_conductance","_apply_reduced_stagnant_film_conductance_model → paper_eq3_conduit_conductance","none","cD, d and L → segment g and series g [Nt] mol/s per unit X_B","project writes dry conductance to phase; immutable dry archive used later","No native Eq. (2) d² rule asserted","V01","OpenPNM size-factor alternative is a distinct option","source+runtime",P,"R1b frozen dry properties"),
("R1a-09","Transformed composition","1,16–17","steps/vapor_diffusion:stagnant_mole_fraction_to_log_variable","reduced vapor solve; initial_timing_inputs derives channel X_B","none","x_water [Np] (1) → X_B (1); inverse -expm1","pure transform; algorithm quantity is X_B, not mol/m3","Native transport accepts scalar degree of freedom","V01,V05","Absolute sign must follow decreasing X_B","source+runtime",P,"R1b units/sign"),
("R1a-10","Vapor reservoir and generation BC mapping","1","steps/vapor_diffusion:_run_openpnm_stagnant_film_transport","solve_physical_vapor_diagnostic → native solve","value BC,rate BC,clear BC","channel X_B and bottom j/(2F) areas → Dirichlet and signed mol/s rates [pore IDs]","each solve installs BCs; archived config is authority for external inputs","Native BC mechanics; project mapping and exclusions","P02,P03","OpenPNM rate BC here is vapor generation, not liquid injection","source+runtime",A,"R1b BC lifecycle"),
("R1a-11","Transport linear solve","1,17","steps/vapor_diffusion:_run_openpnm_stagnant_film_transport","solve_physical_vapor_diagnostic inner solve","FD,run","active g [Nt] mol/s and BCs → X_B [Np]","native algorithm holds matrix, RHS, BC arrays and solved quantity","Native full solve reused unchanged with explicit assembly lifecycle","V01,P03","Rebuild per changed topology or disable cache and replace BCs","native",N,"R1b invalidate matrix"),
("R1a-12","Nodal and throat rate extraction","17","steps/reduced_physical_vapor:solve_physical_vapor_diagnostic","refresh_first_event","rate","X_B [Np], g [Nt] → wet pore signed mol/s; single throat magnitude","algorithm rate reads current phase g; project reports directional vapor and local phase change","Native outward potential rate is incoming water with log transform","V01–V05","Do not infer sign from native throat magnitude. Archived Eq17 rate is not a vapor source BC","source+runtime",N,"R1b read rates once per accepted revision"),
("R1a-13","Gas adjacency and disconnected component constraints","17,project","steps/reduced_physical_vapor:solve_physical_vapor_diagnostic","refresh_first_event after interface ownership","clusters","dry g × gas access, ends, equilibrium masks → active g [Nt] and component anchors","local solve builds active arrays and validates anchored gas components","Native connectivity utilities do not supply wet interface semantics","P05,V11","Unanchored component or nonunique supply stops; no guessed leakage","source+runtime",P,"R1b preserve validated gas graph"),
("R1a-14","Initial nucleation selector","16","steps/reduced_nucleation:detect_reduced_nucleation","predictor/corrector before Level A archive","none","dry RH [Np], X_B, g, BC exclusions → candidate mask and provisional rate","writes diagnostic arrays; no inventory creation","None verified","V05","Strict RH>1 differs from near-equilibrium active-set tolerance","source+runtime",P,"R1b preserve both routes"),
("R1a-15","Complementarity and prospective site identity","16–17","steps/reduced_physical_vapor:solve_physical_vapor_diagnostic","refresh_first_event clones current fixed-T state","FD","wet support and empty candidate [Np] → refreshed active masks, eligible prospective IDs and local mol/s","rate-side copy receives active set; physical volume unchanged","Native solve inside project activation/release","V05,P02","New empty node may release; active toggles need refresh before spending time","source+runtime",P,"R1b retain prospective identities"),
("R1a-16","Interface ownership and once-only Eq18 aggregation","18","steps/reduced_cluster_mass_balance:evaluate_cluster_mass_balance","refresh_first_event → signed scheduling","none","signed pore exchanges and identity map → owner mol/s and m3/s plus gross-local and net-owner totals","pure evaluation with fingerprints; no transport or inventory write","None verified","V05,V08,V10","Attribution is not another diffusion solve; 997 kg/m3 and 0.01801528 kg/mol used","source+runtime",P,"R1b one frozen rate ledger"),
("R1a-17","Growth pressure and eligibility","9","steps/reduced_capillary_pressure:calculate_reduced_capillary_pressure","saved geometry bridge; selector and retraction","Washburn","σ N/m, d m, θ degrees and domain masks → pressures [Nt] Pa and eligibility","project capillary material record, no invasion write","Native cylindrical pressure confirmed on equal inputs","V06,P04","Native pressure alone cannot express reservoir or owner exclusions","source+runtime",P,"R1b preserve ordering semantics"),
("R1a-18","Monotone IP comparator","9","tests/a0_r1_0/run:v06","disposable V06 diagnostic only","IP,inlet","single monotone eligible graph and pressure → invasion order","writes algorithm sequence, no signed inventory or elapsed clock","Native comparator only","P04","run() has no callback, per-owner time or partial-reversal input in installed version","native",N,"reference-only comparator"),
("R1a-19","Cluster-specific growth frontier","9,project","steps/reduced_invasion_candidates:select_reduced_invasion_candidates","plan_growth → exclusive arbitration","neighbors","stable owner, full source, capacity and masks → eligible candidates per owner","reads authoritative state; returns proposals","Native adjacency reused; project ordering and available capacity","V06,V07","Unreachable lower pressure cannot win","source+runtime",P,"R1b event candidates"),
("R1a-20","Exact ties, competing claims and rebinding","project","steps/reduced_capillary_competition:arbitrate","plan_growth; stage_signed_interval → reconcile_after_contact","none","proposals and reservations → unique throat/pore claims or deterministic refusal","project pending ledger copied and versioned by state revision","None verified","V06,V10,V11","Cross-sign sharing has explicit unsupported stop","source+runtime",O,"R1b transactional resource claims"),
("R1a-21","One signed physical inventory","project","steps/reduced_liquid_ownership:build_evolution_state","growth, withdrawal and checkpoint validation","clusters","volumes/capacities [Np,Nt] m3, endpoints [Nt,2], owner IDs → derived flags/components","project commits volume arrays then rebuilds derived fields; native graph labels are temporary","Native connectivity can validate ordinary bond graph, not contact or persistent IDs","P05,V11,V12","Keep subthreshold positive parcels; gas access differs from liquid connected","source+runtime",P,"R1b establish authoritative state"),
("R1a-22","Locally accessible signed recession","9,19","steps/reduced_retraction:select_retraction","plan_signed_interval → withdrawal_stages","neighbors","gas paths and signed owner rate → selected eligible entry and withdrawal volume","returns proposals only; current Approach A uses 60 degrees and no applied 20 kPa","Native topology query is not physical drainage","V09,V11","Separate pressure-gated control; uncalibrated receding angle","source+runtime",P,"R1b reuse eligible retreat"),
("R1a-23","Microgeometry for interrupted attached sources","project","steps/reduced_retraction:reconstruct_retraction","stage_signed_interval → follow-up refresh","none","trial volumes and directional ends → supported contacts/split or refusal","trial remains isolated if source support cannot be established","None verified","P06,V11,V12,Step10e archives","Unresolved mouth persistence, orphan attribution and full–partial discontinuity","source+runtime",U,"scientific review beyond R1a"),
("R1a-24","Common event clock","19","steps/reduced_bidirectional_events:plan_signed_interval","continue_signed_once before stage","none","eligible demand m3 and signed rate m3/s → minimum exact rational time s","read-only plan; no elapsed time written before validated stage","Native IP has no signed common clock","P04,V10","Zero net contributes no completion time; do not advance below time resolution","source+runtime",O,"R1b transaction boundary"),
("R1a-25","First credit and signed material accounting","18–19","steps/reduced_initial_liquid_accumulation:initial_pore_increments","advance_initial_liquid_once; later signed stage and audit","none","prospective nucleus + authorized time → one stored increment m3","writes only trial child's volume; lineage promoted with credit","None verified","V05,V10","Qin/Qout zero in signed benchmark. Future terms enter owner volume rate once","source+runtime",P,"R1b source ledger"),
("R1a-26","Stage, audit, reject or refresh","19,project","diagnostics/reduced_step10d:continue_signed_once","Continuation.advance","FD","parent checkpoint → staged child with new rates or refusal, elapsed and signed ledger","local copies; parent remains unchanged; optional onset refresh invalidates all rates","Native solve reused, orchestration stays in project","P03,P06","Conservation audit and independent oracle checks are intentional, not redundant solves","source+runtime",O,"R1b callbacks around native solve"),
("R1a-27","Checkpoint and deterministic reload","project","diagnostics/reduced_step10d:load_signed_checkpoint","Continuation.load → reduced_step12c.load_checkpoint","none","JSON revision, claims, rate fingerprint, event ratio, parent hash → verified accepted snapshot","verified reload reconstructs arrays, no serialized algorithm/cache","None verified","P05,P06","Only once child save and verified readback complete may it become current parent","source+runtime",O,"R1b accepted commit policy"),
("R1a-28","Closed reference liquid outlet","project","diagnostics/reduced_step10e:configuration","Continuation.__init__","none","reference settings → closed outlet policy; signed liquid outflow 0 m3/s","driver records policy only","None verified","P01,Step10e","Breakthrough/contact is not a flux","source",P,"Level 0 retained"),
("R1a-29","Breakthrough and discharge alternatives","project","steps/global_pseudotime:_remove_liquid_at_channel_outlet","legacy global_pseudotime only; not signed Level A","none","legacy outlet path and rates → legacy withdrawal; new Level A outlet TBD","Legacy state only; no signed reference write","None verified","Handover §9","Ideal sink 12e.1, finite resistance after 13, coupled channel FlowMEX later","source",D,"Track A 12e.1 / after 13"),
("R1a-30","Independent liquid injection","project","steps/operating_point_boundary_conditions:derive_boundary_conditions_from_operating_point","reference derives vapor source only","none","j and area → current vapor generation; future liquid Qin m3/s separate","No signed Level A injection writer exists","None verified","Handover 12e.2","Native IP inlet seeds eligibility, supplies no conservative liquid mass","source",D,"12e.2 comparative source accounting"),
("R1a-31","Latent power and thermal solve","15","steps/reduced_latent_heat:reduced_latent_heat_source","reduced pipeline predictor/corrector → solve_heat_transfer","Fourier","q [Np] mol/s × ΔH J/mol → signed W → T [Np] K","upstream predictor/corrector active in reduced thermal route; fixed-T event loads corrected T","Native Fourier unchanged; project maps latent power","source audit","No refreshed event heat feedback or solid dual network here","source",D,"Step 13 signed event recoupling"),
)


OWNERSHIP = (
("coords, conns, IDs, region labels","Network constructor/Route A loader","OpenPNM solve, project topology and ownership","geometry/setup change only","reference geometry; no resampling at event","shared network permitted, no trial geometry writes"),
("external BC, T, dry g, X_B^s","accepted configuration + fixed corrected provider","solver and capillary/ledger audit","boundary/temperature/material revision","archive inputs and fingerprint","trial cannot modify source; BC object scoped per solve"),
("pore/throat volume, elapsed clock","signed stage transaction","capacity, transport geometry, event planner","positive approved interval","accepted checkpoint","copies discarded on rejection"),
("contacts and stable physical owner IDs","contact reconciliation in stage transaction","gas graph, routing, Eq18 and pending claims","supported fill, drain, onset or split","accepted checkpoint","unsupported contact causes whole-stage refusal"),
("gas access, wet/full and labels","build_evolution_state derives from volume/contact (no independent edits)","physical vapor and drainage","accepted or supported scratch topology revision","validated derived arrays","rebuild from exact authoritative volume/contact"),
("pending claims and completed events","plan_growth arbitration with transition-time rebinding","scheduler, restart and conflict checks","revision, owner split/merge, topology completion","pending/completed checkpoint","discard losing/unsupported trial claims"),
("active equilibrium masks and prospective IDs","solve_physical_vapor_diagnostic, applied on rate-side state copy","owner attribution, Eq16 follow-on","equilibrium/transport changes","rate snapshot and revision; zero-volume site only","no direct physical supply/volume write"),
("algorithm BC, A, b, X_B","fresh native FickianDiffusion per active-set iteration","native solution and rate API","each solve, topology/T/BC changes","algorithm discarded; fields serialized","rerun or fresh algorithm, no stale A"),
("signed local q, gross rates, owner q and volume rates","native outward X_B rate → project attribution/Eq18","event scheduler and balance reporting","new solution or owner revision","bound rate fingerprint and state revision","stale snapshots rejected"),
("liquid source/outlet and event latent heat","no active signed Level A writer","future owner rate and thermal provider","not applicable in fixed-T closed benchmark","zero in current policy","future source terms must enter once"),
)


TRACE = (
("V01","1–3,17","R1a-07–12","native geometry and FD on truly free gas node; direct vs activated control","D prescribed, not independent material calibration; active control routes mass to middle pore"),
("V02","17–19","R1a-12,16,24–26","+20 pmol/s and +0.36139 pL at clipped 1 s","fixed contact and boundary"),
("V03","17–19","R1a-12,22,24,26","−20 pmol/s, staged one-second loss and terminal pore depletion","single gas-connected body"),
("V04","17–19","R1a-12,15,24","zero signed flux/volume and no finite event","no finite rate tested at this equilibrium"),
("V05","16–19","R1a-05,14–16,25","independent Antoine, strict selector, first real credit, near-tolerance observation","cold-start active-set difference is numerical, not a physical threshold"),
("V06","9","R1a-17–20","native Washburn and eligible graph IP; tie and unreachable branch","monotone sequence comparator only"),
("V07","9,17–19","R1a-17,19,24,26","growth throat and body stages with refreshed rate","sealed branches leave owner rate unchanged here"),
("V08","17–19","R1a-11–12,16,24,26","opposing net +15 → +10 pmol/s and distant storage","no internal hydraulic flux"),
("V09","9,17–19","R1a-22,24,26","gas accessible 7200 Pa selection and complete retraction","no imposed displacement pressure"),
("V10","18–19","R1a-16,20,24,26","native mixed and prescribed controls, common clock/tie, separate allocations","independent owner signs only; no cross-sign merging"),
("V11","17–19","R1a-13,20–23,26–27","merge, terminal split and alternate loop; refuse ambiguous interrupted bridge","refusal is not physical solution"),
("V12","17–19","R1a-15–16,21–24,26–27","+208.333 to −125 pmol/s prescribed endpoint switch; tiny storage and rollback","no autonomous cycle; imposed rewet separate"),
)


def source_anchor(spec):
    module,symbol = spec.split(":")
    file = module if module.startswith("tests/") else "openpnm_project/"+module
    path = ROOT/(file+".py")
    nodes = ast.walk(ast.parse(path.read_text(encoding="utf-8-sig")))
    node = next(n for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==symbol)
    return f"{file}.py:{symbol}",f"{node.lineno}–{node.end_lineno}"


def native_signature(names):
    if names=="none":
        return "none verified"
    return "; ".join(f"{API[key].__module__}.{API[key].__qualname__}{inspect.signature(API[key])}"
                     for key in names.split(","))


def csv_file(name,headers,rows):
    with (OUT/name).open("x",encoding="utf-8",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def tables():
    rows = []
    for i,job,eq,spec,caller,apis,fields,writer,coverage,evidence,limit,confidence,decision,next_owner in ROWS:
        anchor,lines = source_anchor(spec)
        rows.append((i,job,eq,anchor,lines,caller,native_signature(apis),op.__version__,fields,writer,
                     coverage,evidence,limit,decision,confidence,next_owner))
    csv_file("reuse_inventory.csv",
        ("id","responsibility","equation","source_symbol","lines","actual_caller","installed_api","openpnm_version",
         "in_out_units_dimensions","writer_and_side_effect","native_coverage","evidence","limitation",
         "disposition","confidence","next_owner_or_gate"),rows)
    csv_file("state_ownership.csv",("field","authoritative_writer","readers","refresh_trigger","persistence","rollback"),OWNERSHIP)
    csv_file("equation_test_trace.csv",("case","equation","inventory_ids","verified_scope","remaining_limit"),TRACE)
    return Counter(row[-2] for row in ROWS)
