"""Post-solve checks and records for the publication experiments."""

import csv
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import casadi as ca
import matplotlib
import numpy as np
import scipy
from scipy.stats import norm

from src.ocp_description import OcpDescription
from src.utils import vecToSymm


def solver_summary(solver: Any) -> dict:
    """Keep outer iterations distinct from the last nominal IPOPT iteration count."""
    nominal = getattr(solver, "_solver_nominal", solver)
    stats = nominal._solver.stats()
    summary = {
        "return_status": stats.get("return_status", "unknown"),
        "ipopt_iterations": stats.get("iter_count"),
    }
    if hasattr(solver, "dXnom_norm_hist"):
        summary["outer_iterations"] = len(solver.dXnom_norm_hist)
        summary["return_status"] = (
            "Converged" if solver.success else
            "Maximum_Outer_Iterations_Exceeded" if nominal.success else
            stats.get("return_status", "unknown")
        )
    return summary


def check_trajectory(
    ocp: OcpDescription, params: Any, X: np.ndarray, U: np.ndarray,
    P: Any, K: Any, theta: np.ndarray, *, tolerance: float = 1e-4,
) -> dict:
    """Evaluate the original cost and common linearized feasibility residuals.

    These checks concern the paper's Gaussian approximation, not the nonlinear
    system's true chance-constraint probabilities.
    They run after the timed solve and ignore any nominal-subproblem slacks.
    """
    theta = np.asarray(theta, dtype=float).reshape(-1)
    stochastic = params.model != "nominal"
    covariance = (
        np.asarray(P, dtype=float) if isinstance(P, list) else
        np.asarray([vecToSymm(np.asarray(P)[:, k], ocp.nx) for k in range(ocp.N + 1)])
    )
    covariance_is_finite = np.isfinite(covariance).all()
    check_stochastic = stochastic and covariance_is_finite
    if K is None:
        gains = np.zeros((ocp.N, ocp.nu, ocp.nx))
    elif isinstance(K, list):
        gains = np.asarray(K, dtype=float)
    else:
        gains = np.asarray([
            np.asarray(K)[:, k].reshape(ocp.nu, ocp.nx, order="F")
            for k in range(ocp.N)
        ])
    par = np.asarray(ocp.par_values, dtype=float)
    if par.size == 0:
        par = np.zeros((ocp.npar, ocp.N + 1))
    stage = ca.Function("check_stage", [ocp.x, ocp.u, ocp.theta, ocp.par], [
        ocp.cost_stage_expr, ocp.constr_stage_expr,
        ca.jacobian(ocp.constr_stage_expr, ocp.x),
        ca.jacobian(ocp.constr_stage_expr, ocp.u),
    ])
    terminal = ca.Function("check_terminal", [ocp.x, ocp.theta], [
        ocp.cost_terminal_expr, ocp.constr_terminal_expr,
        ca.jacobian(ocp.constr_terminal_expr, ocp.x),
    ])
    dyn = ca.Function("check_dynamics", [ocp.x, ocp.x_next, ocp.u, ocp.w, ocp.theta, ocp.par], [
        ocp.dyn_discr_expr, ca.jacobian(ocp.dyn_discr_expr, ocp.x),
        ca.jacobian(ocp.dyn_discr_expr, ocp.u), ca.jacobian(ocp.dyn_discr_expr, ocp.w),
    ])
    objective = 0.0
    max_constraint = 0.0
    max_dynamics = 0.0
    max_covariance = 0.0
    quantile = float(norm.ppf(1 - params.violation_probability))
    for k in range(ocp.N):
        cost, h, hx, hu = stage(X[:, k], U[:, k], theta, par[:, k])
        objective += float(cost)
        h = np.asarray(h).reshape(-1)
        if check_stochastic:
            direction = np.asarray(hx) + np.asarray(hu) @ gains[k]
            variance = np.einsum("ij,jk,ik->i", direction, covariance[k], direction)
            # Direct IPOPT does not tighten constraints with identically zero
            # disturbance direction. SIRO/Riccati-ZORO smooth every backoff.
            active = np.any(direction != 0, axis=1)
            if params.model not in {"no_feedback", "state_feedback"}:
                active[:] = True
            h += active * quantile * np.sqrt(np.maximum(variance, 0) + params.backoff_eps)
        max_constraint = max(max_constraint, float(np.max(h, initial=0)))
        f, A, B, Gamma = (np.asarray(value) for value in dyn(
            X[:, k], X[:, k + 1], U[:, k], np.zeros(ocp.nw), theta, par[:, k],
        ))
        max_dynamics = max(max_dynamics, float(np.max(np.abs(X[:, k + 1] - f.reshape(-1)))))
        if check_stochastic:
            F = A + B @ gains[k]
            predicted = F @ covariance[k] @ F.T + Gamma @ np.asarray(ocp.sigma_mat(k, theta)) @ Gamma.T
            if params.covariance_propagation == "qr":
                predicted += params.qr_regularization * np.eye(ocp.nx)
            max_covariance = max(max_covariance, float(np.max(np.abs(covariance[k + 1] - predicted))))
    cost, h, hx = terminal(X[:, -1], theta)
    objective += float(cost)
    h = np.asarray(h).reshape(-1)
    if check_stochastic and h.size:
        direction = np.asarray(hx)
        variance = np.einsum("ij,jk,ik->i", direction, covariance[-1], direction)
        h += quantile * np.sqrt(np.maximum(variance, 0) + params.backoff_eps)
    max_constraint = max(max_constraint, float(np.max(h, initial=0)))
    if params.periodic:
        boundary = float(np.max(np.abs(X[:, -1] - X[:, 0])))
        if check_stochastic:
            boundary = max(boundary, float(np.max(np.abs(covariance[-1] - covariance[0]))))
        fixed = params.fixed_initial_state_periodic_idx
        initial = params.reference_trajectory()[:, 0] if hasattr(params, "reference_trajectory") else params.x0
        if fixed is not None and len(fixed):
            boundary = max(boundary, float(np.max(np.abs(X[fixed, 0] - initial[fixed]))))
    else:
        boundary = float(np.max(np.abs(X[:, 0] - params.x0)))
        if check_stochastic:
            boundary = max(boundary, float(np.max(np.abs(covariance[0]))))
    if theta.size:
        max_constraint = max(max_constraint, float(np.max(ocp.theta_lb - theta)), float(np.max(theta - ocp.theta_ub)))
    min_eigenvalue = float(np.min(np.linalg.eigvalsh(covariance))) if covariance_is_finite else None
    constraints_and_boundary_checked = not stochastic or covariance_is_finite
    residuals = [max_constraint, max_dynamics, max_covariance, boundary]
    return {
        "original_objective": objective,
        "max_constraint_violation": max_constraint if constraints_and_boundary_checked else None,
        "max_dynamics_residual": max_dynamics,
        "max_covariance_residual": max_covariance if covariance_is_finite else None,
        "max_boundary_residual": boundary if constraints_and_boundary_checked else None,
        "min_covariance_eigenvalue": min_eigenvalue,
        "feasibility_tolerance": tolerance,
        "feasible": bool(
            min_eigenvalue is not None and np.isfinite(min_eigenvalue) and min_eigenvalue >= -tolerance
            and np.isfinite(objective) and np.isfinite(X).all() and np.isfinite(U).all()
            and np.isfinite(gains).all() and np.isfinite(theta).all()
            and np.isfinite(residuals).all() and max(residuals) <= tolerance
        ),
        "diagnostic_status": None if covariance_is_finite else "Nonfinite_Covariance",
    }


def write_records(rows: list[dict], path: Path) -> None:
    """Write every attempt, including failures, with a consistent field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def environment_record(params: Any) -> dict:
    """Record numerical settings and software versions alongside measurements."""
    return {
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "casadi": ca.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__, "parameters": asdict(params),
    }
