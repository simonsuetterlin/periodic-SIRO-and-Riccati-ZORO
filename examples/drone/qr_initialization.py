"""Periodic LQR initial guesses for the drone's square-root IPOPT solve."""

import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from src.ocp_description import OcpDescription
from src.utils import symmToVec


def _periodic_lqr_gains(
    A: list[np.ndarray], B: list[np.ndarray], Q: np.ndarray, R: np.ndarray,
) -> list[np.ndarray]:
    """Iterate the backward Riccati recursion over complete periods."""
    value = Q.copy()
    gains = [np.zeros((B_k.shape[1], A_k.shape[0])) for A_k, B_k in zip(A, B)]
    for _ in range(50):
        previous = value
        for k in reversed(range(len(A))):
            gain = -np.linalg.solve(R + B[k].T @ value @ B[k], B[k].T @ value @ A[k])
            closed_loop = A[k] + B[k] @ gain
            value = Q + gain.T @ R @ gain + closed_loop.T @ value @ closed_loop
            gains[k] = gain
        if np.max(np.abs(value - previous)) < 1e-10:
            return gains
    raise RuntimeError("Periodic Riccati initialization failed to converge.")


def _constraint_variances(
    ocp: OcpDescription, X: np.ndarray, U: np.ndarray, theta: np.ndarray,
    covariances: list[np.ndarray], gains: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    stage = ca.Function("stage_jacobian", [ocp.x, ocp.u, ocp.theta, ocp.par], [
        ca.jacobian(ocp.constr_stage_expr, variable) for variable in (ocp.x, ocp.u)
    ])
    terminal = ca.Function("terminal_jacobian", [ocp.x, ocp.theta], [
        ca.jacobian(ocp.constr_terminal_expr, ocp.x)
    ])
    variances = []
    for k in range(ocp.N):
        x_jac, u_jac = map(np.asarray, stage(X[:, k], U[:, k], theta, ocp.par_values[:, k]))
        direction = x_jac + u_jac @ gains[k]
        variances.append(np.einsum("ij,jk,ik->i", direction, covariances[k], direction))
    direction = np.asarray(terminal(X[:, -1], theta))
    terminal_variances = np.einsum("ij,jk,ik->i", direction, covariances[-1], direction)
    return np.maximum(np.column_stack(variances), 1e-12), np.maximum(terminal_variances, 1e-12)


def periodic_lqr_initial_guess(
    ocp: OcpDescription, X: np.ndarray, U: np.ndarray, theta: np.ndarray,
    Q: np.ndarray, R: np.ndarray, qr_regularization: float,
) -> dict[str, np.ndarray]:
    """Initialize feedback, covariance, and variances along a nominal orbit."""
    jacobians = ca.Function("linearization", [ocp.x, ocp.x_next, ocp.u, ocp.w, ocp.theta, ocp.par], [
        ca.jacobian(ocp.dyn_discr_expr, variable) for variable in (ocp.x, ocp.u, ocp.w)
    ])
    A, B, disturbance_covariances = [], [], []
    for k in range(ocp.N):
        A_k, B_k, gamma = map(np.asarray, jacobians(
            X[:, k], X[:, k + 1], U[:, k], 0, theta, ocp.par_values[:, k],
        ))
        A.append(A_k)
        B.append(B_k)
        disturbance_covariances.append(
            gamma @ np.asarray(ocp.sigma_mat(k, theta)) @ gamma.T + qr_regularization * np.eye(ocp.nx)
        )

    gains = _periodic_lqr_gains(A, B, Q, R)
    closed_loop = [A_k + B_k @ gain for A_k, B_k, gain in zip(A, B, gains)]
    monodromy = np.eye(ocp.nx)
    period_noise = np.zeros_like(monodromy)
    for F, W in zip(closed_loop, disturbance_covariances):
        monodromy = F @ monodromy
        period_noise = F @ period_noise @ F.T + W
    # Over one period the covariance update is P_N = monodromy P_0 monodromy.T + period_noise.
    covariance = solve_discrete_lyapunov(monodromy, period_noise)
    covariances = [covariance]
    for F, W in zip(closed_loop, disturbance_covariances):
        covariance = F @ covariance @ F.T + W
        covariances.append(covariance)

    stage_variances, terminal_variances = _constraint_variances(ocp, X, U, theta, covariances, gains)
    return {
        "K": np.column_stack([gain.reshape(-1, order="F") for gain in gains]),
        "P": np.column_stack([np.asarray(symmToVec(P)).reshape(-1) for P in covariances]),
        "Beta_stage_constr": stage_variances,
        "Beta_terminal_constr": terminal_variances,
    }
