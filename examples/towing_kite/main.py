import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

root_dir = Path(__file__).resolve().parents[2]
root_dir_str = str(root_dir)
if root_dir_str not in sys.path:
    sys.path.insert(0, root_dir_str)

from examples.towing_kite.setup_model import KiteParams, rad_per_deg, setup_kite_model
from src.experiment_utils import check_trajectory, solver_summary
from src.solver_nominal_ocp import OptionsSolver, SolverNominalOcp
from src.utils import CovariancePropagation, build_solver, symmToVec


@dataclass(frozen=True)
class Scenario:
    model: str
    periodic: bool
    covariance_propagation: CovariancePropagation = "covariance"


@dataclass
class KiteRunResult:
    """Trajectory and solve status shared by the standalone and comparison plots."""

    params: KiteParams
    X: np.ndarray
    U: np.ndarray
    P: list[np.ndarray] | np.ndarray | None
    solve_time: float
    objective_value: float | None
    success: bool
    initialization_time: float = 0.0
    diagnostics: dict = field(default_factory=dict)

    @property
    def computation_time(self) -> float:
        """Wall time for the solve and any separate nominal initialization."""
        return self.solve_time + self.initialization_time


SCENARIOS: dict[str, Scenario] = {
    "nominal_nonperiodic": Scenario(model="nominal", periodic=False),
    "no_feedback_nonperiodic": Scenario(model="no_feedback", periodic=False),
    "state_feedback_nonperiodic": Scenario(model="state_feedback", periodic=False),
    "siro_nonperiodic": Scenario(model="SIRO", periodic=False),
    "riccati_zoro_nonperiodic": Scenario(model="RICCATI_ZORO", periodic=False),
    "riccati_zoro_constant_nonperiodic": Scenario(model="RICCATI_ZORO_FIXED_WEIGHTS", periodic=False),
    "nominal_periodic": Scenario(model="nominal", periodic=True),
    "no_feedback_periodic": Scenario(model="no_feedback", periodic=True),
    "state_feedback_periodic": Scenario(model="state_feedback", periodic=True),
    "state_feedback_qr_periodic": Scenario(model="state_feedback", periodic=True, covariance_propagation="qr"),
    "siro_periodic": Scenario(model="SIRO", periodic=True),
    "riccati_zoro_periodic": Scenario(model="RICCATI_ZORO", periodic=True),
    "riccati_zoro_constant_periodic": Scenario(model="RICCATI_ZORO_FIXED_WEIGHTS", periodic=True),
}

SKIPPED_SCENARIOS: set[str] = {
    "no_feedback_periodic",
    "state_feedback_nonperiodic",
    "state_feedback_periodic",
}

ALL_WORKING_SCENARIOS: tuple[str, ...] = tuple(
    scenario_name for scenario_name in SCENARIOS if scenario_name not in SKIPPED_SCENARIOS
)


def build_kite_params(scenario: Scenario) -> KiteParams:
    return KiteParams(
        N=80,  # shooting intervals
        dt=0.3,  # s
        E0=5,
        v0=10,  # m/s
        ctilde=0.028,
        rho=1,  # kg/m^3
        L=400,  # m
        A=300,  # m^2
        beta=0,  # rad
        hmin=100,  # m
        hmax=300,  # m
        umin=-10,
        umax=10,
        x0=np.array([30 * rad_per_deg, 20 * rad_per_deg, 0]),  # [phi, theta, psi] in rad
        riccati_step_regu=0.0,  # SIRO/Riccati-ZORO Riccati-step regularization
        nominal_step_regu=0.0,  # SIRO/Riccati-ZORO nominal-step regularization
        std_procnoise=1e-4 * np.ones(3),  # process-noise std for the three states
        std_wind=1,  # m/s
        violation_probability=0.1,
        backoff_eps=1e-4,  # variance smoothing inside the backoff square root
        linear_solver="mumps",  # IPOPT linear solver; HSL options include "ma27", "ma57", "ma97"
        model=scenario.model,
        periodic=scenario.periodic,
        covariance_propagation=scenario.covariance_propagation,
        qr_regularization=1e-16,  # covariance increment used only by QR propagation
        feedback_regularization=1e-5 if scenario.covariance_propagation == "qr" else 0.0,
        nominal_initialization=scenario.covariance_propagation == "qr",
        fixed_initial_state_periodic_idx=np.array([1]),  # Fix theta_0 to remove periodic phase ambiguity.
        periodic_riccati_solver="iterative",  # options: "iterative" fixed point or "newton" residual solve
        periodic_covariance_solver="iterative",  # options: "iterative" fixed point or "newton" residual solve
    )


def solve_kite(kite_params: KiteParams) -> KiteRunResult:
    """Solve one kite configuration without plotting."""
    ocp = setup_kite_model(kite_params, periodic=kite_params.periodic)
    x0 = kite_params.x0
    p0_state_feedback = np.zeros((ocp.nx, ocp.nx))

    opts_nlpsol = {
        "ipopt.linear_solver": kite_params.linear_solver,
        "ipopt.max_iter": 5000,
    }
    if kite_params.covariance_propagation == "qr":
        # Keep the bound push small relative to the covariance factors.
        opts_nlpsol.update({
            "ipopt.mu_strategy": "adaptive",
            "ipopt.bound_push": 1e-8,
            "ipopt.bound_frac": 1e-8,
        })
    solver_opts = opts_nlpsol.copy()
    if kite_params.covariance_propagation == "qr":
        solver_opts["ipopt.obj_scaling_factor"] = 1e-3
    solver = build_solver(
        ocp,
        kite_params.model,
        periodic=kite_params.periodic,
        violation_probability=kite_params.violation_probability,
        x0=x0,
        p0_state_feedback=p0_state_feedback,
        backoff_eps=kite_params.backoff_eps,
        opts_nlpsol=solver_opts,
        periodic_riccati_solver=kite_params.periodic_riccati_solver,
        periodic_covariance_solver=kite_params.periodic_covariance_solver,
        riccati_step_regu=kite_params.riccati_step_regu,
        nominal_step_regu=kite_params.nominal_step_regu,
        covariance_propagation=kite_params.covariance_propagation,
        qr_regularization=kite_params.qr_regularization,
        feedback_regularization=kite_params.feedback_regularization,
    )

    x_init = np.array([x0] * (kite_params.N + 1)).T
    u_init = np.zeros((ocp.nu, kite_params.N))
    theta_init = np.ones(ocp.ntheta)
    P_init = np.tile(symmToVec(1e-2 * np.eye(ocp.nx)), (1, kite_params.N + 1))
    K_init = np.zeros((ocp.nx * ocp.nu, kite_params.N))
    P0_disturbance_init = np.zeros((ocp.nx, ocp.nx))

    initialization_time = 0.0
    if kite_params.nominal_initialization:
        nominal = SolverNominalOcp(
            ocp=ocp,
            model="nominal",
            periodic=kite_params.periodic,
            X0=x0,
            options=OptionsSolver(opts_nlpsol=opts_nlpsol),
        )
        nominal.set_initial_guess(X=x_init, U=u_init, Theta=theta_init)
        initialization_tic = time.perf_counter()
        x_init, u_init, *_, theta_init = nominal.solve(silent=True)
        initialization_time = time.perf_counter() - initialization_tic
        if not nominal.success:
            raise RuntimeError("Nominal kite initialization did not converge.")

    solver.set_initial_guess(
        X=x_init,
        U=u_init,
        Theta=theta_init,
        P=P_init,
        K=K_init,
        P0=P0_disturbance_init,
    )

    solve_tic = time.perf_counter()
    solution = solver.solve()
    solve_time = time.perf_counter() - solve_tic
    x_opt, u_opt, P_opt, K_opt = solution[:4]
    diagnostics = solver_summary(solver)
    diagnostics.update(check_trajectory(ocp, kite_params, x_opt, u_opt, P_opt, K_opt, solution[-1]))
    objective_value = diagnostics["original_objective"]

    return KiteRunResult(
        params=kite_params,
        X=x_opt,
        U=u_opt,
        P=P_opt,
        solve_time=solve_time,
        objective_value=objective_value,
        success=bool(getattr(solver, "success", False)),
        initialization_time=initialization_time,
        diagnostics=diagnostics,
    )


def solve_scenario(scenario_name: str, show_plots: bool = True) -> tuple[float | None, float | None]:
    if scenario_name not in SCENARIOS:
        supported = ", ".join(SCENARIOS)
        raise ValueError(f"Unsupported scenario '{scenario_name}'. Supported scenarios: {supported}.")

    kite_params = build_kite_params(SCENARIOS[scenario_name])
    result = solve_kite(kite_params)
    print(f"scenario: {scenario_name}")
    print(f"objective value: {result.objective_value}")
    print(f"optimizer converged: {result.success}")
    print(f"computation time: {result.computation_time:.6f} s")
    if kite_params.nominal_initialization:
        print(f"nominal initialization time: {result.initialization_time:.6f} s")

    if not result.success:
        return None, None

    if not show_plots:
        return result.computation_time, result.objective_value

    import matplotlib.pyplot as plt

    from examples.towing_kite.plot import STYLE_NAME, visualize_kite_results
    from src.visualizations_general import latexify_plots

    latexify_plots(fontsize=12)
    mark_initial_state = not kite_params.periodic
    with plt.style.context(STYLE_NAME):
        visualize_kite_results(
            params=kite_params,
            X=result.X,
            U=result.U,
            P=result.P,
            title=f"{kite_params.model} (QR)" if kite_params.covariance_propagation == "qr" else kite_params.model,
            mark_initial_state=mark_initial_state,
            objective_value=result.objective_value,
            optimizer_converged=result.success,
        )
    return result.computation_time, result.objective_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the towing-kite scenarios.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--scenario", choices=SCENARIOS.keys(), help="Run one scenario.")
    mode_group.add_argument("--all", action="store_true", help="Run all supported scenarios.")
    parser.add_argument("--runs", type=int, default=1, help="Attempts per scenario. Default: 1.")
    parser.add_argument("--no-plots", action="store_true", help="Disable Matplotlib output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be at least 1.")

    scenario_names = ALL_WORKING_SCENARIOS if args.all else (args.scenario,)
    convergence_times: dict[str, list[float]] = {
        scenario_name: [] for scenario_name in scenario_names
    }

    # One solve per scenario per round keeps repeated comparisons interleaved.
    for run_idx in range(args.runs):
        for scenario_name in scenario_names:
            print(f"\nRun {run_idx + 1}/{args.runs}: {scenario_name}")
            convergence_time, _ = solve_scenario(
                scenario_name,
                show_plots=not args.no_plots and run_idx == 0,
            )
            if convergence_time is not None and np.isfinite(convergence_time):
                convergence_times[scenario_name].append(float(convergence_time))

    print("\nTiming summary")
    for scenario_name, samples in convergence_times.items():
        if not samples:
            print(f"  {scenario_name}: no successful runs")
            continue
        samples_array = np.asarray(samples, dtype=float)
        mean_time = float(np.mean(samples_array))
        std_time = float(np.std(samples_array, ddof=0))
        print(
            f"  {scenario_name}: {mean_time:.6f} ± {std_time:.6f} s "
            f"({len(samples)}/{args.runs} successful)"
        )


if __name__ == "__main__":
    main()
