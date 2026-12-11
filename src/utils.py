from dataclasses import fields, replace
from typing import Literal

import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


CovariancePropagation = Literal["covariance", "qr"]


def _copy_dynamic_ocp_attributes(src, dst):
    """Copy runtime attributes that are not represented in the OCP dataclass fields."""
    dataclass_field_names = {field.name for field in fields(src)}
    for attr, value in vars(src).items():
        if attr not in dataclass_field_names:
            setattr(dst, attr, value)
    return dst


def vecToSymm(Pvec, nx):
    """Reconstruct an nx-by-nx symmetric matrix from its lower-triangular vector form."""
    if isinstance(Pvec, ca.SX):
        P_symm = ca.tril2symm(ca.SX(ca.Sparsity.lower(nx), Pvec))
    elif isinstance(Pvec, ca.MX):
        P_symm = ca.tril2symm(ca.MX(ca.Sparsity.lower(nx), Pvec))
    elif isinstance(Pvec, (ca.DM, np.ndarray)):
        # Assign both triangles directly to preserve nonfinite entries.
        rows, cols = ca.Sparsity.lower(nx).get_triplet()
        entries = np.asarray(Pvec, dtype=float).reshape(-1)
        P_symm = np.empty((nx, nx), dtype=float)
        P_symm[rows, cols] = entries
        P_symm[cols, rows] = entries
    else:
        raise ValueError("Unsupported type in vecToSymm.")

    return P_symm


def vecToLower(Lvec, nx):
    """Reconstruct an nx-by-nx lower-triangular matrix from packed entries."""
    sparsity = ca.Sparsity.lower(nx)
    if isinstance(Lvec, ca.SX):
        return ca.SX(sparsity, Lvec)
    if isinstance(Lvec, ca.MX):
        return ca.MX(sparsity, Lvec)
    if isinstance(Lvec, ca.DM):
        return ca.DM(sparsity, Lvec)
    if isinstance(Lvec, np.ndarray):
        values = ca.DM(np.asarray(Lvec, dtype=float).reshape(-1, 1))
        return ca.DM(sparsity, values).full()
    raise ValueError("Unsupported type in vecToLower.")


def symmToVec(P: ca.SX | np.ndarray) -> ca.DM:
    """Pack the lower-triangular entries of a symmetric matrix into a vector."""
    if isinstance(P, np.ndarray):
        P = ca.DM(P)

    return P[P.sparsity().makeDense()[0].get_lower()]


def solve_periodic_adjoint(closed_loop_matrices: list[np.ndarray], stage_cost_matrices: list[np.ndarray], residual_tol: float = 1e-8,) -> list[np.ndarray]:
    """Solve Lambda_k = D_k + F_k.T Lambda_(k+1) F_k, Lambda_N = Lambda_0."""
    if not closed_loop_matrices or len(closed_loop_matrices) != len(stage_cost_matrices):
        raise ValueError("Periodic adjoint requires equally sized, nonempty F and D sequences.")

    nx = closed_loop_matrices[0].shape[0]
    monodromy = np.eye(nx)
    for F_k in closed_loop_matrices:
        monodromy = F_k @ monodromy
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(monodromy))))
    if not np.isfinite(spectral_radius) or spectral_radius >= 1.0:
        raise RuntimeError(
            "Periodic adjoint requires a stable closed loop; "
            f"monodromy spectral radius is {spectral_radius:.6g}."
        )

    affine_term = np.zeros((nx, nx))
    for F_k, D_k in zip(reversed(closed_loop_matrices), reversed(stage_cost_matrices)):
        affine_term = D_k + F_k.T @ affine_term @ F_k

    lambda_0 = solve_discrete_lyapunov(monodromy.T, affine_term, method="bilinear")
    lambda_0 = 0.5 * (lambda_0 + lambda_0.T)
    residual = lambda_0 - affine_term - monodromy.T @ lambda_0 @ monodromy
    tolerance = residual_tol * max(1.0, float(np.linalg.norm(lambda_0, ord=np.inf)))
    if not np.isfinite(residual).all() or np.linalg.norm(residual, ord=np.inf) > tolerance:
        raise RuntimeError("Periodic adjoint Lyapunov solve has an excessive residual.")

    adjoints = [lambda_0] * (len(closed_loop_matrices) + 1)
    for k in range(len(closed_loop_matrices) - 1, -1, -1):
        F_k, D_k = closed_loop_matrices[k], stage_cost_matrices[k]
        adjoint_k = D_k + F_k.T @ adjoints[k + 1] @ F_k
        adjoints[k] = 0.5 * (adjoint_k + adjoint_k.T)
    return adjoints


def integrate_RK4(x_expr, u_expr, w_expr, theta_expr, t, xdot_expr, dt, n_steps=1):
    """Discretize continuous dynamics with fourth-order Runge-Kutta integration."""
    h = dt / n_steps
    x_end = x_expr
    xdot_fun = ca.Function("xdot", [x_expr, u_expr, w_expr, theta_expr, t], [xdot_expr])

    for step in range(n_steps):
        t_step = t + step * h
        k_1 = xdot_fun(x_end, u_expr, w_expr, theta_expr, t_step)
        k_2 = xdot_fun(x_end + 0.5 * h * k_1, u_expr, w_expr, theta_expr, t_step + 0.5 * h)
        k_3 = xdot_fun(x_end + 0.5 * h * k_2, u_expr, w_expr, theta_expr, t_step + 0.5 * h)
        k_4 = xdot_fun(x_end + h * k_3, u_expr, w_expr, theta_expr, t_step + h - 1e-15)

        x_end = x_end + (1 / 6) * (k_1 + 2 * k_2 + 2 * k_3 + k_4) * h

    return x_end


def build_solver(
    ocp,
    model: str,
    *,
    periodic: bool,
    violation_probability: float,
    x0: np.ndarray,
    p0_state_feedback: np.ndarray,
    backoff_eps: float,
    periodic_riccati_solver: str,
    periodic_covariance_solver: str,
    riccati_step_regu: float,
    nominal_step_regu: float = 0.0,
    riccati_zoro_max_iter: int | None = None,
    riccati_constraint_uncertainty_scale: float = 1.0,
    riccati_objective_uncertainty_scale: float = 1.0,
    riccati_add_const_cost: bool = False,
    riccati_min_control_weight: float = 1e-6,
    smooth_eps: float = 1e6,
    opts_nlpsol: dict | None = None,
    covariance_propagation: CovariancePropagation = "covariance",
    qr_regularization: float = 1e-16,
    feedback_regularization: float = 0.0,
):
    if model not in {"nominal", "no_feedback", "state_feedback", "SIRO", "RICCATI_ZORO", "RICCATI_ZORO_FIXED_WEIGHTS", "ZORO"}:
        raise ValueError(
            "Unsupported model for the publication code space. "
            "Use one of: 'nominal', 'no_feedback', 'state_feedback', 'SIRO', "
            "'RICCATI_ZORO', 'RICCATI_ZORO_FIXED_WEIGHTS', 'ZORO'."
        )

    if model not in {"no_feedback", "state_feedback"} and (
        covariance_propagation != "covariance" or feedback_regularization != 0.0
    ):
        raise ValueError("Covariance propagation and feedback regularization require a direct stochastic solver.")

    solver_opts = dict(opts_nlpsol or {})
    ocp = _copy_dynamic_ocp_attributes(ocp, replace(ocp, backoff_eps=backoff_eps))

    if model == "nominal":
        from src.solver_nominal_ocp import OptionsSolver, SolverNominalOcp

        return SolverNominalOcp(
            ocp=ocp,
            model="nominal",
            periodic=periodic,
            X0=x0,
            options=OptionsSolver(opts_nlpsol=solver_opts),
        )

    if model in {"no_feedback", "state_feedback"}:
        from src.solver_nominal_ocp import OptionsSolver
        from src.solver_stochastic_ocp import SolverStochasticOcp

        return SolverStochasticOcp(
            ocp=ocp,
            model=model,
            violation_probability=violation_probability,
            periodic=periodic,
            X0=x0,
            P0_state_feedback=p0_state_feedback,
            options=OptionsSolver(opts_nlpsol=solver_opts),
            covariance_propagation=covariance_propagation,
            qr_regularization=qr_regularization,
            feedback_regularization=feedback_regularization,
        )

    solver_opts["ipopt.print_level"] = 0
    solver_opts["print_time"] = 0
    from src.solver_riccati_zoro import OptionsRiccatiZoro, RiccatiConstraintCost, SolverRiccatiZoro

    if model == "SIRO":
        riccati_cost = RiccatiConstraintCost.LAGRANGE_MULTIPLIERS
        gradient_correction = True
        compute_riccati = True
        riccati_only_use_const_cost = False
    elif model == "RICCATI_ZORO":
        riccati_cost = RiccatiConstraintCost.HESSIAN_LOG
        gradient_correction = False
        compute_riccati = True
        riccati_only_use_const_cost = False
    elif model == "RICCATI_ZORO_FIXED_WEIGHTS":
        riccati_cost = RiccatiConstraintCost.NONE
        gradient_correction = False
        compute_riccati = True
        riccati_only_use_const_cost = True
    else:
        riccati_cost = RiccatiConstraintCost.NONE
        gradient_correction = False
        compute_riccati = False
        riccati_only_use_const_cost = False
        ocp = _copy_dynamic_ocp_attributes(
            ocp,
            replace(ocp, state_feedback_gain=np.zeros((ocp.nu, ocp.nx))),
        )

    riccati_opts = OptionsRiccatiZoro(
        gradient_correction=gradient_correction,
        compute_riccati=compute_riccati,
        riccati_only_use_const_cost=riccati_only_use_const_cost,
        riccati_add_const_cost=riccati_add_const_cost if model == "RICCATI_ZORO" else False,
        riccati_min_control_weight=riccati_min_control_weight,
        riccati_constraint_cost=riccati_cost,
        **({} if riccati_zoro_max_iter is None else {"max_iter": riccati_zoro_max_iter}),
        backoff_eps=backoff_eps,
        opts_nlpsol=solver_opts,
        violation_probability=violation_probability,
        periodic=periodic,
        periodic_riccati_solver=periodic_riccati_solver,
        periodic_covariance_solver=periodic_covariance_solver,
        riccati_step_regu=riccati_step_regu,
        nominal_step_regu=nominal_step_regu,
        riccati_constraint_uncertainty_scale=riccati_constraint_uncertainty_scale,
        riccati_objective_uncertainty_scale=riccati_objective_uncertainty_scale,
        smooth_eps=smooth_eps,
    )
    return SolverRiccatiZoro(
        ocp=ocp,
        options=riccati_opts,
        X0=x0,
        P0=p0_state_feedback,
    )
