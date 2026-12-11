import time

import casadi as ca
import numpy as np
from scipy.stats import norm

from src.ocp_description import OcpDescription
from src.solver_nominal_ocp import OptionsSolver, SolverNominalOcp, _extract_ipopt_time
from src.utils import CovariancePropagation, symmToVec, vecToLower, vecToSymm


class SolverStochasticOcp(SolverNominalOcp):
    def __init__(
        self,
        ocp: OcpDescription,
        model: str,
        violation_probability: float,
        periodic: bool,
        X0: np.ndarray,
        P0_state_feedback: np.ndarray,
        options: OptionsSolver = OptionsSolver(),
        *,
        covariance_propagation: CovariancePropagation = "covariance",
        qr_regularization: float = 1e-16,
        feedback_regularization: float = 0.0,
        **unused,
    ):
        if model not in {"no_feedback", "state_feedback"}:
            raise ValueError("Model not supported by the publication stochastic solver.")
        if covariance_propagation not in {"covariance", "qr"}:
            raise ValueError("covariance_propagation must be 'covariance' or 'qr'.")
        if covariance_propagation == "qr" and (model != "state_feedback" or not periodic):
            raise ValueError("QR covariance propagation requires periodic state feedback.")
        if not np.isfinite(qr_regularization) or qr_regularization < 0.0:
            raise ValueError("qr_regularization must be finite and nonnegative.")
        if not np.isfinite(feedback_regularization) or feedback_regularization < 0.0:
            raise ValueError("feedback_regularization must be finite and nonnegative.")
        if feedback_regularization != 0.0 and model != "state_feedback":
            raise ValueError("Feedback regularization requires state feedback.")

        self.violation_probability = violation_probability
        self.P0_state_feedback = P0_state_feedback
        self.covariance_propagation = covariance_propagation
        self.qr_regularization = qr_regularization
        self.feedback_regularization = feedback_regularization

        super().__init__(ocp=ocp, model=model, periodic=periodic, X0=X0, options=options)

    def _build_solver(self) -> None:
        self._build_stochastic_solver()

    @staticmethod
    def _qr_covariance_factor(
        L: ca.SX,
        A_cl: ca.SX,
        Gamma: ca.SX,
        Sigma: ca.SX,
        regularization: float,
    ) -> ca.SX:
        """Factor A_cl L L.T A_cl.T + Gamma Sigma Gamma.T + regularization I.

        Sigma must admit a Cholesky factor.
        Positive regularization keeps the QR input full column rank, including at L = 0.
        """
        _, R_next = ca.qr(ca.vertcat(
            L.T @ A_cl.T,
            ca.chol(Sigma) @ Gamma.T,
            np.sqrt(regularization) * ca.SX.eye(L.size1()),
        ))
        # Choose the factor with nonnegative diagonal, consistent with the L_cov bounds.
        signs = ca.if_else(ca.diag(R_next) < 0.0, -1.0, 1.0)
        return R_next.T @ ca.diag(signs)

    def linearize_discrete_dynamics(self, x_k, x_next, u_k, par_k=None, theta=None):
        dyn_discr_expr = self.ocp.dyn_discr_expr
        if self.ocp.nw > 0:
            dyn_discr_expr = ca.substitute(dyn_discr_expr, self.ocp.w, ca.DM.zeros(self.ocp.nw))

        a_expr = ca.jacobian(dyn_discr_expr, self.ocp.x)
        b_expr = ca.jacobian(dyn_discr_expr, self.ocp.u)

        a_fun = ca.Function("A_fun", [self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.theta, self.ocp.par], [a_expr])
        b_fun = ca.Function("B_fun", [self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.theta, self.ocp.par], [b_expr])
        if theta is None:
            theta = ca.DM.zeros(self.ocp.ntheta)
        if par_k is None:
            par_k = ca.DM.zeros(self.ocp.npar)
        return np.array(a_fun(x_k, x_next, u_k, theta, par_k).full()), np.array(b_fun(x_k, x_next, u_k, theta, par_k).full())

    @staticmethod
    def controllability_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        n = A.shape[0]
        blocks = [B]
        a_power = np.eye(n)
        for _ in range(1, n):
            a_power = a_power @ A
            blocks.append(a_power @ B)
        return np.concatenate(blocks, axis=1)

    def compute_controllability(self, x_k, x_next, u_k, par_k=None, theta=None, tol=1e-9):
        """Check if controllability holds for the given problem."""
        A, B = self.linearize_discrete_dynamics(x_k, x_next, u_k, par_k=par_k, theta=theta)
        C = self.controllability_matrix(A, B)
        return A, B, C, np.linalg.matrix_rank(C, tol=tol)

    def _build_stochastic_solver(self) -> None:
        stage_constr_fun = ca.Function("stage_constr_fun", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par], [self.ocp.constr_stage_expr, ca.jacobian(self.ocp.constr_stage_expr, self.ocp.x).T, ca.jacobian(self.ocp.constr_stage_expr, self.ocp.u).T])
        terminal_constr_fun = ca.Function("terminal_constr_fun", [self.ocp.x, self.ocp.theta], [self.ocp.constr_terminal_expr, ca.jacobian(self.ocp.constr_terminal_expr, self.ocp.x).T])
        theta_constr_fun = ca.Function("theta_constr_fun", [self.ocp.theta], [self.ocp.constr_theta_expr]) if self.ocp.constr_theta_expr.shape[0] > 0 else None
        stage_cost_fun = ca.Function("stage_cost_fun", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par], [self.ocp.cost_stage_expr])
        terminal_cost_fun = ca.Function("terminal_cost_fun", [self.ocp.x, self.ocp.theta], [self.ocp.cost_terminal_expr])
        dynamics_fun = ca.Function("dynamics_fun", [self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.w, self.ocp.theta, self.ocp.par], [self.ocp.dyn_discr_expr, ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.x), ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.u), ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.w)])
        backoff_factor = norm.ppf(1 - self.violation_probability)

        X = ca.SX.sym("X", self.ocp.nx, self.ocp.N + 1)
        U = ca.SX.sym("U", self.ocp.nu, self.ocp.N)
        n_pvec = self.ocp.nx * (self.ocp.nx + 1) // 2
        L_cov = ca.SX.sym("L_cov", n_pvec, self.ocp.N + 1)
        lmat = lambda k: vecToLower(L_cov[:, k], self.ocp.nx)
        P = ca.horzcat(*[symmToVec(lmat(k) @ lmat(k).T) for k in range(self.ocp.N + 1)])
        K = ca.SX.sym("K", self.ocp.nx * self.ocp.nu, self.ocp.N)
        Theta = ca.SX.sym("Theta", self.ocp.ntheta)
        Par_prob = ca.SX.sym("Par_prob", self.ocp.npar, self.ocp.N + 1)
        Beta_stage_constr = ca.SX.sym("Beta_stage_constr", self.ocp.n_stage_constr, self.ocp.N)
        Beta_terminal_constr = ca.SX.sym("Beta_terminal_constr", self.ocp.n_terminal_constr)

        pmat = lambda k: vecToSymm(P[:, k], self.ocp.nx)
        kmat = lambda k: ca.reshape(K[:, k], self.ocp.nu, self.ocp.nx)
        sigma_mat = lambda k: self.ocp.sigma_mat(k, Theta)

        variance_funs = []
        for k in range(self.ocp.N + 1):
            a_x_sym = ca.SX.sym(f"a_x_{k}", self.ocp.nx)
            a_u_sym = ca.SX.sym(f"a_u_{k}", self.ocp.nu)
            variance_funs.append(ca.Function(f"variance_k_{k}", [a_x_sym, a_u_sym, X, U, L_cov, K, Theta], [self.get_variance(k, a_x_sym, a_u_sym, P, K)]))

        lb_X, ub_X = -np.inf * np.ones(X.shape), np.inf * np.ones(X.shape)
        lb_U, ub_U = -np.inf * np.ones(U.shape), np.inf * np.ones(U.shape)
        lb_K, ub_K = -np.inf * np.ones(K.shape), np.inf * np.ones(K.shape)
        lb_L_cov, ub_L_cov = -np.inf * np.ones(L_cov.shape), np.inf * np.ones(L_cov.shape)
        rows, cols = ca.Sparsity.lower(self.ocp.nx).get_triplet()
        diagonal_indices = [i for i, (row, col) in enumerate(zip(rows, cols)) if row == col]
        lb_L_cov[diagonal_indices, :] = 0.0
        lb_Theta, ub_Theta = np.asarray(self.ocp.theta_lb, dtype=float).reshape(Theta.shape), np.asarray(self.ocp.theta_ub, dtype=float).reshape(Theta.shape)
        lb_Beta_stage_constr, ub_Beta_stage_constr = np.zeros(Beta_stage_constr.shape), np.inf * np.ones(Beta_stage_constr.shape)
        lb_Beta_terminal_constr, ub_Beta_terminal_constr = np.zeros(Beta_terminal_constr.shape), np.inf * np.ones(Beta_terminal_constr.shape)

        no_feedback_args = [X, U, Theta, L_cov, Beta_stage_constr, Beta_terminal_constr]
        state_feedback_args = [X, U, K, Theta, L_cov, Beta_stage_constr, Beta_terminal_constr]
        no_feedback_lb_args = [lb_X, lb_U, lb_Theta, lb_L_cov, lb_Beta_stage_constr, lb_Beta_terminal_constr]
        no_feedback_ub_args = [ub_X, ub_U, ub_Theta, ub_L_cov, ub_Beta_stage_constr, ub_Beta_terminal_constr]
        state_feedback_lb_args = [lb_X, lb_U, lb_K, lb_Theta, lb_L_cov, lb_Beta_stage_constr, lb_Beta_terminal_constr]
        state_feedback_ub_args = [ub_X, ub_U, ub_K, ub_Theta, ub_L_cov, ub_Beta_stage_constr, ub_Beta_terminal_constr]

        if self.model == "no_feedback":
            decvar_args, lb_args, ub_args = no_feedback_args, no_feedback_lb_args, no_feedback_ub_args
        else:
            decvar_args, lb_args, ub_args = state_feedback_args, state_feedback_lb_args, state_feedback_ub_args
        decvar = ca.veccat(*decvar_args)
        extract_args = list(decvar_args)
        extract_args[3 if self.model == "no_feedback" else 4] = P
        self._extract_traj = ca.Function("extract_traj", [decvar], extract_args)
        self._traj_to_vec = ca.Function("traj_to_vec", decvar_args, [decvar])
        self._lbx = self._traj_to_vec(*lb_args).full().flatten()
        self._ubx = self._traj_to_vec(*ub_args).full().flatten()

        fixed_idx = getattr(self.ocp, "fixed_initial_state_idx_for_periodic", None)
        if self.periodic:
            periodic_covariance = L_cov if self.covariance_propagation == "qr" else P
            g = [X[:, 0] - X[:, self.ocp.N], periodic_covariance[:, 0] - periodic_covariance[:, self.ocp.N]]
            if fixed_idx is not None:
                fixed_idx = np.array(fixed_idx, dtype=int).flatten()
                if fixed_idx.size > 0:
                    g.append(X[fixed_idx, 0] - self.X0[fixed_idx])
            elif self.ocp.fixed_initial_state_for_periodic:
                g.append(X[:, 0] - self.X0)
        else:
            g = [X[:, 0] - self.X0, P[:, 0] - symmToVec(self.P0_state_feedback)]

        h = []
        L_real = 0
        L = 0

        for k in range(self.ocp.N):
            par_k = Par_prob[:, k]
            f_value, A_k, B_k, Gamma_k = dynamics_fun(X[:, k], X[:, k + 1], U[:, k], 0, Theta, par_k)
            g.append(X[:, k + 1] - f_value)
            if self.model == "no_feedback":
                g.append(symmToVec(pmat(k + 1) - A_k @ pmat(k) @ A_k.T - Gamma_k @ sigma_mat(k) @ Gamma_k.T))
            else:
                A_cl = A_k + B_k @ kmat(k)
                if self.covariance_propagation == "qr":
                    L_next = self._qr_covariance_factor(lmat(k), A_cl, Gamma_k, sigma_mat(k), self.qr_regularization)
                    g.append(symmToVec(lmat(k + 1) - L_next))
                else:
                    g.append(symmToVec(pmat(k + 1) - A_cl @ pmat(k) @ A_cl.T - Gamma_k @ sigma_mat(k) @ Gamma_k.T))

            h_val, a_x, a_u = stage_constr_fun(X[:, k], U[:, k], Theta, par_k)
            if a_x.shape[1] > 0:
                variance_stage_vals = variance_funs[k].map(self.ocp.n_stage_constr)(a_x, a_u, X, U, L_cov, K, Theta).T
                for i in range(a_x.shape[1]):
                    if a_x[:, i].is_zero() and (a_u[:, i].is_zero() or self.model == "no_feedback"):
                        h.append(h_val[i])
                    else:
                        h.append(variance_stage_vals[i] - Beta_stage_constr[i, k])
                        h.append(h_val[i] + backoff_factor * ca.sqrt(Beta_stage_constr[i, k] + self.ocp.backoff_eps))

            stage_cost = stage_cost_fun(X[:, k], U[:, k], Theta, par_k)

            L_real += stage_cost
            L += stage_cost

        if theta_constr_fun is not None:
            theta_constr_val = theta_constr_fun(Theta)
            for i in range(theta_constr_val.shape[0]):
                h.append(theta_constr_val[i])

        terminal_constr, a_x_terminal = terminal_constr_fun(X[:, self.ocp.N], Theta)
        if a_x_terminal.shape[1] > 0:
            zero_terminal = ca.SX.zeros(self.ocp.nu, a_x_terminal.shape[1])
            variance_terminal_vals = variance_funs[self.ocp.N].map(a_x_terminal.shape[1])(a_x_terminal, zero_terminal, X, U, L_cov, K, Theta).T
            for i in range(a_x_terminal.shape[1]):
                if a_x_terminal[:, i].is_zero():
                    h.append(terminal_constr[i])
                else:
                    h.append(variance_terminal_vals[i] - Beta_terminal_constr[i])
                    h.append(terminal_constr[i] + backoff_factor * ca.sqrt(Beta_terminal_constr[i] + self.ocp.backoff_eps))

        terminal_cost = terminal_cost_fun(X[:, self.ocp.N], Theta)

        L_real += terminal_cost
        L += terminal_cost
        if self.model == "state_feedback":
            L += self.feedback_regularization * ca.sumsqr(K)
        g_eq = ca.vertcat(*g)
        h_ineq = ca.vertcat(*h)
        constraints = ca.vertcat(g_eq, h_ineq)
        self._constr_lb = np.concatenate([np.zeros(g_eq.shape[0]), -np.inf * np.ones(h_ineq.shape[0])])
        self._constr_ub = np.zeros(constraints.shape[0])

        par_prob_vec = ca.veccat(Par_prob)
        self._solver = ca.nlpsol("solver", "ipopt", {"x": decvar, "f": L, "g": constraints, "p": par_prob_vec}, self.options.opts_nlpsol)
        self._decvar = decvar
        self._X = X
        self._U = U
        self._Theta = Theta
        self._P = P
        self._L_cov = L_cov
        self._extract_L_cov = ca.Function("extract_L_cov", [decvar], [L_cov])
        self._partraj_to_vec = ca.Function("par_to_vec", [Par_prob], [par_prob_vec])
        self._Par_prob_val = np.zeros(Par_prob.shape)
        self._L_real = L_real
        self._L_real_fun = ca.Function("L_real_fun", [self._decvar, par_prob_vec], [L_real])
        self.set_parameter_values(self.ocp.par_values)

    def get_variance(self, k, a, a_tilde, P, K=None, **unused):
        if self.model == "no_feedback" or k == self.ocp.N:
            return self.energy_norm_squared(a, vecToSymm(P[:, k], self.ocp.nx))
        return self.energy_norm_squared(a + ca.reshape(K[:, k], self.ocp.nu, self.ocp.nx).T @ a_tilde, vecToSymm(P[:, k], self.ocp.nx))

    def energy_norm_squared(self, x, A):
        return x.T @ A @ x

    @staticmethod
    def covariance_to_cholesky_factors(P: np.ndarray, nx: int, N: int) -> np.ndarray:
        n_pvec = nx * (nx + 1) // 2
        P = np.asarray(P, dtype=float)
        if P.shape != (n_pvec, N + 1):
            raise ValueError(f"P must have shape {(n_pvec, N + 1)}, got {P.shape}.")

        factors = []
        for k in range(N + 1):
            P_k = np.asarray(vecToSymm(P[:, k], nx), dtype=float)
            P_k = 0.5 * (P_k + P_k.T)
            eigenvalues, eigenvectors = np.linalg.eigh(P_k)
            scale = max(1.0, np.max(np.abs(eigenvalues)))
            if eigenvalues[0] < -1e-10 * scale:
                raise ValueError(f"Initial covariance at stage {k} is not positive semidefinite: " f"minimum eigenvalue {eigenvalues[0]:.3e}.")

            eigenvalues = np.maximum(eigenvalues, 0.0)
            P_k = (eigenvectors * eigenvalues) @ eigenvectors.T
            if eigenvalues[0] == 0.0:
                P_k += 1e-12 * scale * np.eye(nx)
            factors.append(np.asarray(symmToVec(np.linalg.cholesky(P_k)), dtype=float).reshape(-1))
        return np.column_stack(factors)

    def get_std_list(self, a, a_tilde, P, K=None, Theta=None, **unused):
        std_list = np.zeros(self.ocp.N + 1)
        if Theta is None:
            Theta = getattr(self, "_last_theta_opt", None)
        if Theta is None:
            raise ValueError("Theta must be provided to get_std_list() before solve() has stored an optimal value.")
        for k in range(self.ocp.N + 1):
            val = self.get_variance(k, a, a_tilde, P, K)
            val = np.array(val.full()).reshape(-1)[0] if hasattr(val, "full") else val
            std_list[k] = np.sqrt(max(float(val), 0.0))
        return std_list

    def set_initial_guess(self, X: np.ndarray, U: np.ndarray, K: np.ndarray | None = None, Theta: np.ndarray | None = None, P: np.ndarray | None = None, Beta_stage_constr: np.ndarray | None = None, Beta_terminal_constr: np.ndarray | None = None, **unused) -> None:
        if Theta is None:
            raise ValueError("Theta initial guess must be provided.")
        if P is None:
            raise ValueError("P initial guess must be provided.")
        if K is None:
            K = np.zeros((self.ocp.nx * self.ocp.nu, self.ocp.N))
        if Beta_stage_constr is None:
            Beta_stage_constr = 1e-4 * np.ones((self.ocp.n_stage_constr, self.ocp.N))
        if Beta_terminal_constr is None:
            Beta_terminal_constr = 1e-4 * np.ones((self.ocp.n_terminal_constr, 1))

        L_cov = self.covariance_to_cholesky_factors(P, self.ocp.nx, self.ocp.N)
        if self.model == "no_feedback":
            self._init_guess = self._traj_to_vec(X, U, Theta, L_cov, Beta_stage_constr, Beta_terminal_constr).full().flatten()
        else:
            self._init_guess = self._traj_to_vec(X, U, K, Theta, L_cov, Beta_stage_constr, Beta_terminal_constr).full().flatten()

    def solve(self) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        print("Stochastic OCP with IPOPT")
        tic = time.perf_counter()
        self._sol = self._solver(x0=self._init_guess, lbx=self._lbx, ubx=self._ubx, lbg=self._constr_lb, ubg=self._constr_ub, p=self.par_prob_val_as_vec())
        toc = time.perf_counter()
        try:
            stats = self._solver.stats()
        except RuntimeError:
            stats = {}
        self.ipopt_time = _extract_ipopt_time(stats, toc - tic)
        self.success = bool(stats.get("success", False))
        if stats:
            print(f"{stats.get('return_status', 'unknown')}, {stats.get('iter_count', 'n/a')} iterations.")

        def _to_numpy(val):
            if isinstance(val, np.ndarray):
                return val
            if hasattr(val, "full"):
                return np.array(val.full())
            return np.array(ca.DM(val))

        self.objective_value = float(self._L_real_fun(self._sol["x"], self.par_prob_val_as_vec()))
        if self.model == "no_feedback":
            X_opt, U_opt, Theta_opt, P_opt, *_ = self._extract_traj(self._sol["x"])
            K_opt = None
        else:
            X_opt, U_opt, K_opt, Theta_opt, P_opt, *_ = self._extract_traj(self._sol["x"])
        self._last_L_cov_opt = _to_numpy(self._extract_L_cov(self._sol["x"]))
        self._last_theta_opt = _to_numpy(Theta_opt)
        return _to_numpy(X_opt), _to_numpy(U_opt), _to_numpy(P_opt), None if K_opt is None else _to_numpy(K_opt), None, None, None, None, None, None, self._last_theta_opt
