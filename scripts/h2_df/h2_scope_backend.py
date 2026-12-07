"""H2 DF3 input adapter for the shared H-chain preparation and Q3 routes."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

from h2_df_schedule import bind_rounds, calibration_design, case_rows, digest, enc, exact, read

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = "tol_only_snapshot.npz"
SNAPSHOT_SHA = "62c6481bd1f8b05ec3b399b3a5293873796737866409049d808e8fe432dcacaa"
RECORD = "artifacts/resource_applicability/track_a_h2_outer32_metadata_export/2026-10-23/reference_metadata.json"
RANK = 3
ARCHIVED_SRC = "artifacts/resource_applicability/pr_pf_s2_recomputed/2026-10-22/fixed_provider/src"
WORKER_DIR = "scripts/h2_df"
SOURCE_FILES = [RECORD, f"{ARCHIVED_SRC}/trottertracks/resource_applicability/h6_hash_reuse_v1.py",
                *(f"{WORKER_DIR}/{name}.py" for name in (
                    "h2_scope_backend", "h2_df_schedule", "h2_df_worker", "h2_df_circuits",
                    "h2_df_prices", "h2_df_axes")),
                "scripts/h46_b3_fast_fingerprint.py", "scripts/h46_long_time_native.py",
                "scripts/h46_new2_native.py", "scripts/h46_new2_core.py", "src/trotterlib/h46_m5_plan.py",
                "src/trottertracks/rpe_hchain_preparation_validation.py",
                "src/trottertracks/rpe_hchain_prices.py",
                "src/trottertracks/rpe_hchain_schedule.py",
                "src/trottertracks/rpe_hchain_signal.py", "src/trottertracks/rpe_q3_evaluation.py"]
PACKAGES = {"numpy": "1.26.4", "qiskit": "1.3.0"}


def scope_cases(scope):
    if scope.get("system") != "H2":
        raise ValueError("The H2 adapter requires an H2 scope")
    from trottertracks import rpe_scaled_shots
    from trottertracks.rpe_q3_evaluation import scoped_horizon

    if not scoped_horizon(scope.get("M"), {}):
        raise ValueError("The fixed Q3 evaluator supports M=0 through M=12")
    rpe_scaled_shots.settings(dict(scope["scaled_shots"], M=[scope["M"]]))
    cases = list(case_rows(scope, RANK))
    if "prefixes" in scope["methods"].get("FULL_PF", {}) and scope["methods"]["FULL_PF"]["prefixes"] != [RANK]:
        raise ValueError("H2 Full PF uses the complete rank-3 prefix")
    return cases


def load_inputs(assets, scope):
    import numpy as np
    from trotterlib.df_hamiltonian import DFHamiltonian, PhysicalSector
    from trotterlib.df_partial_randomized_pf import df_hamiltonian_hash
    from trotterlib.pr2_s0_s1_validation import _state_hash

    record = read(ROOT / RECORD)["old_snapshot_receipt"]["saved"]
    raw = (assets / SNAPSHOT).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SNAPSHOT_SHA or record["sha256"] != SNAPSHOT_SHA:
        raise ValueError("H2 original DF snapshot checksum differs")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    ham = DFHamiltonian(float(arrays["constant"].item()), arrays["one_body"], arrays["lambdas"],
                        tuple(arrays["g_matrices"]), record["hamiltonian_metadata"])
    sector = PhysicalSector.spin_sector(n_qubits=4, nelec_alpha=1, nelec_beta=1)
    full, state = arrays["state_vector"], arrays["sector_state_vector"]
    if (ham.n_qubits != 4 or ham.n_blocks != RANK or df_hamiltonian_hash(ham) != record["hamiltonian_hash"]
            or _state_hash(full, state) != record["state_hash"]
            or not np.array_equal(arrays["sector_basis_indices"], sector.basis_indices)
            or not np.array_equal(full[sector.basis_indices], state)):
        raise ValueError("H2 saved Hamiltonian, state or spin sector differs")
    target = record["state_energy"]
    if not -math.pi < -float(exact(scope["h"])) * target < math.pi:
        raise ValueError("H2 target lies outside the initial principal phase branch")
    binding = dict(system="H2", rank=RANK, hamiltonian=record["hamiltonian_hash"], state=record["state_hash"],
                   snapshot=SNAPSHOT_SHA, df=record["raw_df_receipt"]["sha256"], geometry="linear_1Angstrom",
                   basis="STO-3G", df_policy="tol-only1e-8", sector_dimension=len(state))
    return ham, sector, state, target, binding


def b0i_scalar(ham, prefix):
    """Full-Fock trace of omitted squares, using the H-chain lower-triangle convention."""
    scalar = Fraction()
    for g, lam in zip(ham.g_matrices[prefix:], ham.lambdas[prefix:], strict=True):
        diagonal = [Fraction(float(z.real)) for z in g.diagonal()]
        square = sum(x*x for x in diagonal)
        square += 2 * sum(Fraction(float(g[i, j].real))**2 + Fraction(float(g[i, j].imag))**2
                          for i in range(len(g)) for j in range(i))
        scalar += Fraction(float(lam)) * (sum(diagonal)**2 + square) / 4
    return float(scalar)


def use_archived_fingerprint():
    # The fleet fingerprint writer still imports several modules distributed in
    # the archived fixed provider. Resolve only missing modules from that copy.
    import trottertracks.resource_applicability as resource_api
    archived = ROOT / ARCHIVED_SRC
    fallback = str(archived / "trottertracks/resource_applicability")
    if fallback not in resource_api.__path__:
        resource_api.__path__.append(fallback)


def startup(assets, scope):
    from importlib.metadata import version

    if any(version(k) != v for k, v in PACKAGES.items()):
        raise ValueError("H2 requires the fixed NumPy and Qiskit versions")
    for directory in (ROOT / "scripts", ROOT / "src"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    cases = scope_cases(scope)
    ham, sector, state, target, binding = load_inputs(assets, scope)

    use_archived_fingerprint()
    import numpy as np
    from h46_new2_core import occupation_one_body
    from h46_new2_native import prepare
    from h46_long_time_native import sample_requests
    from h46_m5_contract import COMPILER_HASH, core
    from h2_df.h2_df_circuits import CircuitPieces

    preps = {p: prepare(ham, p) for p in sorted({c["prefix"] for c in cases})}
    matrices = [occupation_one_body(ham.one_body, sector)]
    for lam, g in zip(ham.lambdas, ham.g_matrices, strict=True):
        block = occupation_one_body(g, sector)
        matrices.append(lam * (block @ block))
    pr = {c["prefix"] for c in cases if c["method"] == "PR_DF"}
    cut = {c["prefix"] for c in cases if c["method"] == "TRUNCATED_PF"}
    lambdas = {p: preps[p].rte_preparation.symbolic_tail.lambda_r for p in pr}
    tail = {p: sum(matrices[p+1:]) - preps[p].extracted_identity_coefficient * np.eye(len(state)) for p in pr}
    binding = dict(binding, compiler=COMPILER_HASH)
    cases = [bind_rounds(scope, case, binding, lambdas.get(case["prefix"])) for case in cases]
    return SimpleNamespace(cases=cases, binding=binding, target=target, compiler=COMPILER_HASH,
                           helpers={"core": core, "sample_requests": sample_requests}, preparations=preps,
                           preparation_sources={str(p): prep.preparation_hash for p, prep in preps.items()},
                           pieces={p: CircuitPieces(prep) for p, prep in preps.items()}, state=state,
                           matrices=matrices, tail=tail, lambdas=lambdas, identity={p: b0i_scalar(ham, p) for p in cut},
                           constant=ham.constant)


def _set_axis_context(compile_axis, evolution, fingerprints):
    global _axis_context
    _axis_context = compile_axis, evolution, fingerprints


def _compile_axis(axis):
    compile_axis, evolution, fingerprints = _axis_context
    return compile_axis(axis, evolution, fingerprints)


def compile_axis_pair(compile_axis, evolution, fingerprints):
    axes = ("cosine", "sine")
    with multiprocessing.get_context("fork").Pool(2, initializer=_set_axis_context,
            initargs=(compile_axis, evolution, fingerprints)) as pool:
        return dict(zip(axes, pool.map(_compile_axis, axes), strict=True))


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def fixed_plan(scope, state, *, signal_mode="auto", spectral_tail=False):
    contract = dict(system="H2", rank=RANK, packages=PACKAGES, provider_directory=WORKER_DIR,
                    worker_module="h2_df_worker", entry_module="h2_df_prices", priority_function="preparation_priority",
                    startup_source_files=SOURCE_FILES,
                    startup_asset_files=[SNAPSHOT])
    prep_ids = state.preparation_sources
    source = source_hashes()
    owner = digest(dict(scope=scope, binding=state.binding, preparations=prep_ids, contract=contract, source=source))
    from trottertracks.rpe_hchain_price_lowering import exploratory_plan
    from trottertracks.rpe_hchain_preparation_validation import bind_plan
    from trottertracks.rpe_hchain_mapper import horizon_cases
    from trottertracks.rpe_hchain_signal import LIVE_SIGNAL_STARTUP, declared_signal_backend
    from trottertracks.rpe_schedule_search import scoped_coarse_priorities

    cases = horizon_cases(scope, state.cases, state.binding, digest)
    plan = dict(scope=scope, cases=cases, designs=list(calibration_design(state.cases, scope).values()),
                provider_contract=contract, verified_saved_preparations=prep_ids, owner=owner, price_cohort="H2_SCOPE_" + owner, binding=state.binding,
                target=state.target, compiler=state.compiler, provider_files=source,
                signal_backend=dict(mode=signal_mode, spectral_tail=spectral_tail, shared_primitives=True,
                                    startup=dict(rule=LIVE_SIGNAL_STARTUP)),
                adaptive_kappa_mapper={str(p): enc(value) for p, value in state.lambdas.items()})
    plan['exploration_priority'] = scoped_coarse_priorities(cases)
    declared_signal_backend(plan)
    return bind_plan(exploratory_plan(plan))


def deployment_profile(plan_path, assets, round_path, pbs_settings_path):
    """Build the molecule settings for the common controller's hchain_profiles map."""
    plan_path = plan_path.resolve()
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    source = source_hashes()
    if (plan["scope"]["system"] != "H2" or plan["binding"]["snapshot"] != SNAPSHOT_SHA
            or plan["provider_files"] != source or plan["provider_contract"]["startup_source_files"] != SOURCE_FILES):
        raise ValueError("H2 deployment must use the same PLAN, provider and input")
    if hashlib.sha256((assets / SNAPSHOT).read_bytes()).hexdigest() != SNAPSHOT_SHA:
        raise ValueError("H2 deployment snapshot differs")
    # Workers reconstruct the provider from its Git revision. Do not advertise
    # files in a developer's working tree as published by its parent revision.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for path, expected in source.items():
        blob = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
        if blob.returncode or hashlib.sha256(blob.stdout).hexdigest() != expected:
            raise ValueError(f"Provider revision does not contain the selected H2 source: {path}")
    from trottertracks.rpe_hchain_scope import new_scoped_pbs_profile

    offline = read(pbs_settings_path)
    hchain = dict(plan=dict(path=str(plan_path), sha256=hashlib.sha256(raw).hexdigest()),
                  provider_root=str(ROOT), provider_directory=WORKER_DIR, provider_source=dict(commit=commit, files=source),
                  assets=dict(kind="directory", controller_path=str(assets.resolve()), files={SNAPSHOT: SNAPSHOT_SHA}),
                  adaptive_kappa=True, adaptive_price_calibration=True, adaptive_kappa_planning=True)
    template = read(round_path)
    if template["executor"]["scheduler"] != "concurrent" or not set(plan["scope"]["methods"]) <= template["max_new_q3_per_method"].keys():
        raise ValueError("The H2 ROUND must cover the selected methods with the shared concurrent executor")
    profile = new_scoped_pbs_profile(round_path.resolve(), hchain, offline)
    profile["scoped_deployment_input"] = True
    return {"hchain_profiles": {"H2": profile}}


def write_scope_plan(path, assets, scope, *, signal_mode="auto", spectral_tail=False):
    if path.exists():
        raise FileExistsError(path)
    plan = fixed_plan(scope, startup(assets, scope), signal_mode=signal_mode, spectral_tail=spectral_tail)
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(plan, stream, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from trottertracks.rpe_hchain_signal import SIGNAL_MODES

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--scope", type=Path)
    inputs.add_argument("--profile-for-plan", type=Path, help="Print H2 settings for an already fixed PLAN")
    parser.add_argument("--search-parameters", type=Path, help="Shared M, shot grid, PR-DF K and formula choices (JSON)")
    parser.add_argument("--assets", type=Path, help="Directory containing the original H2 snapshot")
    parser.add_argument("--round", type=Path, help="H2 execution template for the selected hosts")
    parser.add_argument("--pbs-settings", type=Path, help="The release's independent pbs_offline_search settings as JSON")
    parser.add_argument("--output", type=Path, help="Build the common deployment pack for a fixed H2 PLAN")
    parser.add_argument("--remote-plan", type=Path)
    parser.add_argument("--remote-transport", type=Path)
    parser.add_argument("--q3-python", type=Path, help="Use a fixed compute-node interpreter for Q3")
    parser.add_argument("--preparation-python", type=Path, help="Use a fixed compute-node interpreter for preparation")
    parser.add_argument("--preparation-openblas-core", help="Pin the OpenBLAS core for preparation")
    parser.add_argument("--write-plan", type=Path,
                        help="Numerically prepare a new PLAN.json")
    parser.add_argument("--signal-backend", choices=SIGNAL_MODES, help="Fix a signal backend in a new PLAN")
    parser.add_argument("--spectral-tail", action=argparse.BooleanOptionalAction, help="Select spectral tail evaluation")
    args = parser.parse_args()
    if not args.write_plan and (args.signal_backend is not None or args.spectral_tail is not None):
        parser.error("Signal settings apply to a new --write-plan PLAN")
    deployment_options = (args.remote_plan, args.remote_transport, args.q3_python,
                          args.preparation_python, args.preparation_openblas_core)
    if args.profile_for_plan:
        if args.search_parameters:
            parser.error("--search-parameters applies when creating a new --scope PLAN")
        if args.assets is None or args.round is None or args.pbs_settings is None or args.write_plan:
            parser.error("--profile-for-plan requires --assets, --round and --pbs-settings")
        if args.output is None and any(deployment_options):
            parser.error("Deployment options require --output")
        if args.output is not None and (args.remote_plan is None or args.remote_transport is None):
            parser.error("--output requires --remote-plan and --remote-transport")
        config = deployment_profile(args.profile_for_plan, args.assets, args.round, args.pbs_settings)
        if args.output is None:
            print(json.dumps(config, indent=2))
        else:
            from prepare_hchain_exploratory_profile import prepare_profile

            settings = config["hchain_profiles"]["H2"]["hchain"]
            prepare_profile(settings, read(args.round), settings["pbs_offline_search"], read(args.profile_for_plan),
                            args.output.resolve(), args.remote_plan, args.remote_transport,
                            preparation_python=args.preparation_python,
                            preparation_openblas_core=args.preparation_openblas_core, q3_python=args.q3_python)
        return
    if args.output is not None or any(deployment_options):
        parser.error("Deployment options are used with --profile-for-plan")
    if args.round is not None or args.pbs_settings is not None:
        parser.error("--round and --pbs-settings are used with --profile-for-plan")
    if args.assets is not None and args.write_plan is None:
        parser.error("--assets is used with --write-plan or --profile-for-plan")
    from trottertracks.rpe_hchain_search_parameters import configure

    scope = configure(read(args.scope), read(args.search_parameters) if args.search_parameters else {})
    cases = scope_cases(scope)
    if args.write_plan is None:
        result = dict(system="H2", counts=Counter(c["method"] for c in cases), scientific_calls=0)
        if 'horizons' in scope:
            result['horizons'] = {M: result['counts'] for M in scope['horizons']}
        print(json.dumps(result))
        return
    if args.assets is None or args.write_plan.exists():
        parser.error("--write-plan requires --assets and a new output file")
    write_scope_plan(args.write_plan, args.assets, scope, signal_mode=args.signal_backend or "auto",
                     spectral_tail=args.spectral_tail is True)


if __name__ == "__main__":
    main()
