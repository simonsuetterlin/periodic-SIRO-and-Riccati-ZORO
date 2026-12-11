"""Run the planar-drone scenarios from the publication code directory."""

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.drone.qr_initialization import periodic_lqr_initial_guess  # noqa: E402
from examples.drone.setup_model import DroneParams, setup_drone_ocp  # noqa: E402
from src.experiment_utils import check_trajectory, solver_summary  # noqa: E402
from src.solver_nominal_ocp import OptionsSolver, SolverNominalOcp  # noqa: E402
from src.utils import CovariancePropagation, build_solver, symmToVec  # noqa: E402


@dataclass(frozen=True)
class Scenario:
    model: str
    periodic: bool
    covariance_propagation: CovariancePropagation = "covariance"


SCENARIOS = {
    f"{name}_{'periodic' if periodic else 'nonperiodic'}": Scenario(model, periodic)
    for periodic in (False, True)
    for name, model in (
        ("nominal", "nominal"),
        ("no_feedback", "no_feedback"),
        ("state_feedback", "state_feedback"),
        ("siro", "SIRO"),
        ("riccati_zoro", "RICCATI_ZORO"),
        ("riccati_zoro_constant", "RICCATI_ZORO_FIXED_WEIGHTS"),
    )
}
SCENARIOS["state_feedback_qr_periodic"] = Scenario("state_feedback", True, "qr")


@dataclass
class DroneResult:
    params: DroneParams
    X: np.ndarray
    U: np.ndarray
    P: Any
    K: Any
    solve_time: float
    objective_value: float | None
    success: bool
    diagnostics: dict = field(default_factory=dict)
    initialization_time: float = 0.0

    @property
    def computation_time(self) -> float:
        """Wall time for the solve and any separate nominal/LQR initialization."""
        return self.solve_time + self.initialization_time


def build_drone_params(
    scenario: Scenario, flight_area_distance: float = -0.02
) -> DroneParams:
    """Numerical settings for the planar-drone benchmark."""
    return DroneParams(
        dt=0.05,
        N=50,
        max_fl=4.0,
        max_fr=4.0,
        x0=np.zeros(6),
        goal=np.array([1.5, 1.5]),
        reference_type="infinity" if scenario.periodic else "point",
        reference_center=(1.0, 1.0),
        reference_radius=0.25,
        flight_area_distance=flight_area_distance if scenario.periodic else None,
        pz_min=-0.05,
        std_w=np.array([0.0, 0.0, 0.5, 0.5, 0.0, 0.2]),
        linear_solver="mumps",
        model=scenario.model,
        periodic=scenario.periodic,
        covariance_propagation=scenario.covariance_propagation,
        qr_regularization=1e-16,
        feedback_regularization=1e-6 if scenario.covariance_propagation == "qr" else 0.0,
        periodic_lqr_initialization=scenario.covariance_propagation == "qr",
        fixed_initial_state_periodic_idx=np.array([0, 1])
        if scenario.periodic
        else None,
        violation_probability=0.1,
        backoff_eps=1e-5,
        periodic_riccati_solver="iterative",
        periodic_covariance_solver="iterative",
        riccati_step_regu=0.0,
        nominal_step_regu=0.0,
    )


def _initial_control_guess(params: DroneParams) -> np.ndarray:
    if params.reference_type not in {"circle", "infinity"}:
        return np.tile(params.u_equilibrium[:, None], (1, params.N))
    x_ref = params.reference_trajectory()
    ax = np.gradient(x_ref[2], params.dt, edge_order=2)[:-1]
    az = np.gradient(x_ref[3], params.dt, edge_order=2)[:-1]
    pitch_acc = np.gradient(x_ref[5], params.dt, edge_order=2)[:-1]
    thrust = params.mass * np.sqrt(ax**2 + (az + params.gravity) ** 2)
    difference = params.inertia * pitch_acc / params.arm_length
    guess = np.vstack(((thrust - difference) / 2, (thrust + difference) / 2))
    return np.clip(guess, 0, np.array([[params.max_fl], [params.max_fr]]))


def _add_constraint_slack(ocp):
    """Apply the linear 1e4 slack penalty for SIRO/Riccati-ZORO."""
    from dataclasses import replace

    import casadi as ca

    stage = ca.SX.sym("s_stage", ocp.n_stage_constr)
    terminal = ca.SX.sym("s_terminal", ocp.n_terminal_constr)
    return replace(
        ocp,
        slack_stage=stage,
        slack_terminal=terminal,
        constr_stage_expr=ocp.constr_stage_expr - stage,
        constr_terminal_expr=ocp.constr_terminal_expr - terminal,
        cost_stage_expr=ocp.cost_stage_expr + 1e4 * ca.sum1(stage),
        cost_terminal_expr=ocp.cost_terminal_expr + 1e4 * ca.sum1(terminal),
    )


def solve_scenario(
    scenario_name: str,
    flight_area_distance: float = -0.02,
) -> DroneResult:
    if scenario_name not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario {scenario_name!r}; choose from {', '.join(SCENARIOS)}"
        )

    params = build_drone_params(SCENARIOS[scenario_name], flight_area_distance)
    ocp = setup_drone_ocp(params)
    original_ocp = ocp
    if params.model in {"SIRO", "RICCATI_ZORO", "ZORO"}:
        ocp = _add_constraint_slack(ocp)

    x_ref = params.reference_trajectory()
    x0 = x_ref[:, 0] if params.periodic else np.asarray(params.x0, dtype=float)
    nominal_options = {
        "ipopt.linear_solver": params.linear_solver,
        "ipopt.max_iter": 5000,
    }
    opts_nlpsol = nominal_options.copy()
    if params.covariance_propagation == "qr":
        # Keep the bound push small relative to the covariance factors.
        opts_nlpsol.update({
            "ipopt.mu_strategy": "adaptive",
            "ipopt.bound_push": 1e-8,
            "ipopt.bound_frac": 1e-8,
        })
    solver = build_solver(
        ocp,
        params.model,
        periodic=params.periodic,
        violation_probability=params.violation_probability,
        x0=x0,
        p0_state_feedback=np.zeros((ocp.nx, ocp.nx)),
        backoff_eps=params.backoff_eps,
        opts_nlpsol=opts_nlpsol,
        covariance_propagation=params.covariance_propagation,
        qr_regularization=params.qr_regularization,
        feedback_regularization=params.feedback_regularization,
        periodic_riccati_solver=params.periodic_riccati_solver,
        periodic_covariance_solver=params.periodic_covariance_solver,
        riccati_step_regu=params.riccati_step_regu,
        nominal_step_regu=params.nominal_step_regu,
        riccati_add_const_cost=True,
        riccati_min_control_weight=1e-8,
    )

    x_init = (
        x_ref.copy()
        if params.periodic
        else np.linspace(x0, params.x_goal, params.N + 1).T
    )
    u_init = _initial_control_guess(params)
    theta_init = np.ones(ocp.ntheta)
    initialization_time = 0.0
    if params.periodic_lqr_initialization:
        nominal = SolverNominalOcp(
            ocp=ocp, model="nominal", periodic=params.periodic, X0=x0,
            options=OptionsSolver(opts_nlpsol={
                **nominal_options, "ipopt.print_level": 0, "print_time": False, "ipopt.sb": "yes",
            }),
        )
        nominal.set_initial_guess(X=x_init, U=u_init, Theta=theta_init)
        initialization_start = time.perf_counter()
        x_init, u_init, *_, theta_init = nominal.solve(silent=True)
        if not nominal.success:
            raise RuntimeError("Nominal drone initialization did not converge.")
        uncertainty_guess = periodic_lqr_initial_guess(
            ocp, x_init, u_init, theta_init, params.Q, params.R, params.qr_regularization,
        )
        initialization_time = time.perf_counter() - initialization_start
    else:
        uncertainty_guess = {
            "P": np.tile(symmToVec(1e-2 * np.eye(ocp.nx)), (1, params.N + 1)),
            "K": np.zeros((ocp.nx * ocp.nu, params.N)),
        }
    solver.set_initial_guess(X=x_init, U=u_init, Theta=theta_init, **uncertainty_guess)

    solve_start = time.perf_counter()
    solution = solver.solve()
    solve_time = time.perf_counter() - solve_start
    X, U, P, K = solution[:4]
    diagnostics = solver_summary(solver)
    diagnostics.update(check_trajectory(original_ocp, params, X, U, P, K, solution[-1]))
    objective = diagnostics["original_objective"]
    return DroneResult(
        params, X, U, P, K, solve_time, objective, bool(solver.success), diagnostics,
        initialization_time=initialization_time,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--scenario", choices=SCENARIOS)
    choice.add_argument(
        "--all", action="store_true", help="Run all periodic scenarios."
    )
    parser.add_argument(
        "--distance", type=float, default=-0.02, help="Flight-area offset d in metres."
    )
    parser.add_argument("--runs", type=int, default=1, help="Attempts per scenario.")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be at least 1")
    names = (
        (name for name in SCENARIOS if name.endswith("_periodic"))
        if args.all
        else (args.scenario,)
    )
    for name in names:
        times = []
        for run in range(args.runs):
            result = solve_scenario(name, args.distance)
            print(
                f"{name} run {run + 1}/{args.runs}: converged={result.success}, "
                f"objective={result.objective_value}, computation_time={result.computation_time:.6f} s"
            )
            if result.success:
                times.append(result.computation_time)
                if not args.no_plots and run == 0:
                    import matplotlib.pyplot as plt
                    from examples.drone.plot import (
                        plot_spatial_trajectory,
                        plot_time_series,
                    )

                    plot_spatial_trajectory(result.params, result.X, result.P)
                    plot_time_series(result.params, result.X, result.U)
                    plt.show()
        if times:
            print(
                f"{name}: {np.mean(times):.6f} ± {np.std(times):.6f} s "
                f"({len(times)}/{args.runs} successful)"
            )


if __name__ == "__main__":
    main()
