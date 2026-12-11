import time
from dataclasses import dataclass, field
import casadi as ca
import numpy as np

from src.ocp_description import OcpDescription

@dataclass
class OptionsSolver:
   """Container for solver options passed through to CasADi"""
   opts_nlpsol: dict = field(default_factory=dict)  # options passed to casadi.nlpsol

class SolverNominalOcp:
    def __init__(
        self,
        ocp: OcpDescription,
        model: str,
        periodic: bool,
        X0: np.ndarray | None = None,
        nominal_step_regu: float = 0.0,
        options: OptionsSolver = OptionsSolver(),
    ):
        self.ocp = ocp
        self.model = model
        self.periodic = periodic
        self.options = options
        self.X0 = X0
        self.nominal_step_regu = nominal_step_regu
        self._build_solver()
        self.success = False
        self._sol = None
        self.objective_value = None
        self.objective_value_with_slack = None
        self.ipopt_time = 0.0


    def _build_solver(self) -> None:
            self._build_solver_nominal()

    def _build_solver_nominal(self) -> None:
        # dynamics and cost functions
        dyn_expr = ca.substitute(self.ocp.dyn_discr_expr, self.ocp.w, 0) # nominal dynamics are defined without disturbance
        dyn_func = ca.Function("dyn", [self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.theta, self.ocp.par], [dyn_expr])
        if self.ocp.n_slack_stage > 0:
            stage_cost_func = ca.Function("stage_cost", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par, self.ocp.slack_stage], [self.ocp.cost_stage_expr])
            stage_constr_func = ca.Function("stage_constr", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par, self.ocp.slack_stage], [self.ocp.constr_stage_expr, ca.jacobian(self.ocp.constr_stage_expr, self.ocp.x).T, ca.jacobian(self.ocp.constr_stage_expr, self.ocp.u).T],)
            stage_cost_no_slack_expr = ca.substitute(self.ocp.cost_stage_expr, self.ocp.slack_stage, ca.SX.zeros(self.ocp.n_slack_stage))
            stage_cost_no_slack_func = ca.Function("stage_cost_no_slack", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par], [stage_cost_no_slack_expr])
        else:
            stage_cost_func = ca.Function("stage_cost", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par], [self.ocp.cost_stage_expr])
            stage_constr_func = ca.Function("stage_constr", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par], [self.ocp.constr_stage_expr, ca.jacobian(self.ocp.constr_stage_expr, self.ocp.x).T, ca.jacobian(self.ocp.constr_stage_expr, self.ocp.u).T],)
            stage_cost_no_slack_func = stage_cost_func
        if self.ocp.n_slack_terminal > 0:
            terminal_cost_func = ca.Function("terminal_cost", [self.ocp.x, self.ocp.theta, self.ocp.slack_terminal], [self.ocp.cost_terminal_expr])
            terminal_constr_func = ca.Function("terminal_constr", [self.ocp.x, self.ocp.theta, self.ocp.slack_terminal], [self.ocp.constr_terminal_expr])
            terminal_cost_no_slack_expr = ca.substitute(self.ocp.cost_terminal_expr, self.ocp.slack_terminal, ca.SX.zeros(self.ocp.n_slack_terminal))
            terminal_cost_no_slack_func = ca.Function("terminal_cost_no_slack", [self.ocp.x, self.ocp.theta], [terminal_cost_no_slack_expr])
        else:
            terminal_cost_func = ca.Function("terminal_cost", [self.ocp.x, self.ocp.theta], [self.ocp.cost_terminal_expr])
            terminal_constr_func = ca.Function("terminal_constr", [self.ocp.x, self.ocp.theta], [self.ocp.constr_terminal_expr])
            terminal_cost_no_slack_func = terminal_cost_func
        theta_constr_func = ca.Function("theta_constr", [self.ocp.theta], [self.ocp.constr_theta_expr])

        # build OCP
        # decision variables
        X = ca.SX.sym("X", self.ocp.nx, self.ocp.N+1)
        U = ca.SX.sym("U", self.ocp.nu, self.ocp.N)
        Theta = ca.SX.sym("Theta", self.ocp.ntheta)
        S_slack_stage = ca.SX.sym("S_slack_stage", self.ocp.n_slack_stage, self.ocp.N)
        S_slack_terminal = ca.SX.sym("S_slack_terminal", self.ocp.n_slack_terminal)
        
        decvar_xu = [ca.veccat(X[:,k], U[:,k]) for k in range(self.ocp.N)] + [X[:,self.ocp.N]]
        decvar_xu_vec = ca.veccat(*decvar_xu)
        decvar_ordered_list = [ca.veccat(X[:,k], U[:,k], S_slack_stage[:,k]) for k in range(self.ocp.N)] + [X[:,self.ocp.N], S_slack_terminal, Theta,]
        # Decision variables ordered as [x0, u0, s0, ..., xN, sN, Theta].
        decvar_vec = ca.veccat(*decvar_ordered_list)
        # to extract state and control trajectories in nice shape from decvar
        self._extract_theta = ca.Function("extract_theta", [decvar_vec], [Theta])
        self._extract_traj = ca.Function("extract_traj", [decvar_vec], [X, U])
        self._traj_to_vec = ca.Function("traj_to_vec", [X, U], [decvar_xu_vec])
        self.extract_traj_xustheta = ca.Function("extract_traj_xustheta", [decvar_vec], [X, U, S_slack_stage, S_slack_terminal, Theta])
        self._traj_to_vec_xustheta = ca.Function("traj_to_vec_xustheta", [X, U, S_slack_stage, S_slack_terminal, Theta], [decvar_vec])

        # upper and lower bounds
        lb_X = -np.inf * np.ones(X.shape)
        ub_X = np.inf * np.ones(X.shape)
        lb_U = -np.inf * np.ones(U.shape)
        ub_U = np.inf * np.ones(U.shape)
        lb_S_slack_stage = np.zeros(S_slack_stage.shape)
        ub_S_slack_stage = np.inf * np.ones(S_slack_stage.shape)
        lb_S_slack_terminal = np.zeros(S_slack_terminal.shape)
        ub_S_slack_terminal = np.inf * np.ones(S_slack_terminal.shape)
        lb_Theta = np.asarray(self.ocp.theta_lb, dtype=float).reshape(Theta.shape)
        ub_Theta = np.asarray(self.ocp.theta_ub, dtype=float).reshape(Theta.shape)

        decvar_lb = (self._traj_to_vec_xustheta(lb_X, lb_U, lb_S_slack_stage, lb_S_slack_terminal, lb_Theta).full().flatten())
        decvar_ub = (self._traj_to_vec_xustheta(ub_X, ub_U, ub_S_slack_stage, ub_S_slack_terminal, ub_Theta).full().flatten())

        self._lbx = decvar_lb
        self._ubx = decvar_ub

        # parameters of OCP definition
        Par_prob = ca.SX.sym("P", self.ocp.npar, self.ocp.N+1)
        par_prob_vec = ca.veccat(Par_prob)
        # to extract parameter trajectory in nice shape from par_var
        self._partraj_to_vec = ca.Function("par_to_vec", [Par_prob], [par_prob_vec])
        self._Par_prob_val = np.zeros(Par_prob.shape)  # default parameter value

        # algorithmic parameters (for algorithms build on top of nominalOCPsolver)
        grad_cor = ca.SX.sym("grad_cor", decvar_xu_vec.shape[0])
        self._grad_cor_val = np.zeros(grad_cor.shape[0])

        y_bar = ca.SX.sym("y_bar", decvar_vec.shape[0])
        self._nominal_ref_val = np.zeros(decvar_vec.shape[0])

        par_all_vec = ca.veccat(par_prob_vec, grad_cor, y_bar)
        self._par_all_to_vec = ca.Function("par_all_to_vec", [par_prob_vec, grad_cor, y_bar], [par_all_vec])

        # backoff variable, for parametric upper bounds (ubg)
        Backoff = ca.SX.sym("Backoff", self.ocp.n_stage_constr, self.ocp.N)
        Backoff_N = ca.SX.sym("Backoff_N", self.ocp.n_terminal_constr)
        backoff_var = ca.veccat(Backoff, Backoff_N)
        # objective
        obj = 0
        obj_no_slack = 0

        constr = []      # constraint expressions
        constr_lb = []    # lower bounds on constraints
        constr_ub = []    # upper bounds on constraints

        # periodicity constraints
        if self.periodic:
            constr.append(X[:, 0] - X[:, self.ocp.N])
            constr_lb.append(np.zeros(self.ocp.nx))
            constr_ub.append(np.zeros(self.ocp.nx))
            fixed_idx = getattr(self.ocp, "fixed_initial_state_idx_for_periodic", None)
            if fixed_idx is not None:
                fixed_idx = np.array(fixed_idx, dtype=int).flatten()
                if fixed_idx.size > 0:
                    constr.append(X[fixed_idx, 0] - self.X0[fixed_idx])
                    constr_lb.append(np.zeros(fixed_idx.shape[0]))
                    constr_ub.append(np.zeros(fixed_idx.shape[0]))
            elif self.ocp.fixed_initial_state_for_periodic:
                constr.append(X[:, 0] - self.X0)
                constr_lb.append(np.zeros(self.ocp.nx))
                constr_ub.append(np.zeros(self.ocp.nx))
        else:
            constr.append(X[:, 0] - self.X0)
            constr_lb.append(np.zeros(self.ocp.nx))
            constr_ub.append(np.zeros(self.ocp.nx))
        

        # iterate through stages
        for k in range(self.ocp.N):
            stage_cost = (stage_cost_func(X[:, k], U[:,k], Theta, Par_prob[:, k], S_slack_stage[:, k]) if self.ocp.n_slack_stage > 0 else stage_cost_func(X[:, k], U[:,k], Theta, Par_prob[:, k]))
            stage_cost_no_slack = stage_cost_no_slack_func(X[:, k], U[:,k], Theta, Par_prob[:, k])

            obj += stage_cost
            obj_no_slack += stage_cost_no_slack

            x_next = dyn_func(X[:,k], X[:, k+1], U[:,k], Theta, Par_prob[:, k])

            # dynamics constraint
            constr.append(X[:,k+1] - x_next)
            constr_lb.append(np.zeros((self.ocp.nx,)))
            constr_ub.append(np.zeros((self.ocp.nx,)))

            # stage constraints
            constr.append(stage_constr_func(X[:,k], U[:,k], Theta, Par_prob[:, k], S_slack_stage[:, k])[0] if self.ocp.n_slack_stage > 0 else stage_constr_func(X[:,k], U[:,k], Theta, Par_prob[:, k])[0])
            constr_lb.append(self.ocp.stage_constr_lb)
            constr_ub.append(self.ocp.stage_constr_ub - Backoff[:, k])

        # terminal cost
        terminal_cost = (terminal_cost_func(X[:, self.ocp.N], Theta, S_slack_terminal) if self.ocp.n_slack_terminal > 0 else terminal_cost_func(X[:, self.ocp.N], Theta))
        terminal_cost_no_slack = terminal_cost_no_slack_func(X[:, self.ocp.N], Theta)
        
        obj += terminal_cost
        obj_no_slack += terminal_cost_no_slack

        constr.append(terminal_constr_func(X[:,self.ocp.N], Theta, S_slack_terminal) if self.ocp.n_slack_terminal > 0 else terminal_constr_func(X[:,self.ocp.N], Theta))
        constr_lb.append(self.ocp.terminal_constr_lb)
        constr_ub.append(self.ocp.terminal_constr_ub - Backoff_N)

        if self.ocp.constr_theta_expr.shape[0] > 0:
            constr.append(theta_constr_func(Theta))
            constr_lb.append(- np.inf * np.ones(self.ocp.constr_theta_expr.shape[0]))
            constr_ub.append(np.zeros(self.ocp.constr_theta_expr.shape[0]))

        constr = ca.veccat(*constr)
        constr_ub = ca.veccat(*constr_ub)
        constr_ub_eval = ca.Function("constr_ub_eval", [Backoff, Backoff_N], [constr_ub])
        self._g_idx_backoff = ca.evalf(ca.sum2(ca.jacobian(constr_ub, backoff_var))).full().nonzero()[0]

        # Keep the reported original cost free of algorithmic correction and regularization.
        # gradient correction (SIRO/ Riccati-ZORO)
        obj += grad_cor.T @ decvar_xu_vec   # gradient correction term

        # nominal step regularization
        if self.nominal_step_regu != 0:
            diff = decvar_vec - y_bar
            obj += 0.5 * self.nominal_step_regu * ca.sumsqr(diff)

        nlp = {"x": decvar_vec, "f": obj, "g": constr, "p": par_all_vec}

        self._solver = ca.nlpsol("solver", "ipopt", nlp, self.options.opts_nlpsol)
        self._decvar = decvar_vec
        self._decvar_xu_vec = decvar_xu_vec
        self._X = X
        self._U = U
        self._Theta = Theta
        self._Par_prob = Par_prob
        self._constr_lb = np.concatenate(constr_lb)
        self._constr_ub_eval = constr_ub_eval
        self._constr_ub = constr_ub_eval(0,0).full().flatten()
        self._L = obj
        self._L_fun = ca.Function("L_fun", [self._decvar, par_all_vec], [obj])
        self._L_no_slack_fun = ca.Function("L_no_slack_fun", [self._decvar, par_all_vec], [obj_no_slack])
        self.set_parameter_values(self.ocp.par_values)

    def solve(self, silent=False) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """
        Solve the OCP for initial state x0.
        Returns state, control, and covariance trajectories with shapes (nx, N+1), (nu, N), and list of (nx, nx) matrices.
        """
        if not silent:
            print("---------------------------------------")
            print("Nominal OCP with IPOPT")
        tic = time.perf_counter()
        self._sol = self._solver(x0=self._init_guess, lbx=self._lbx, ubx=self._ubx, lbg=self._constr_lb, ubg=self._constr_ub, p=self.par_all_val)
        toc = time.perf_counter()
        stats = self._solver.stats()
        self.ipopt_time = _extract_ipopt_time(stats, toc - tic)
        return_status = stats["return_status"]
        self.success = stats["success"]
        self.objective_value_with_slack = float(self._L_fun(self._sol["x"], self.par_all_val))
        self.objective_value = float(self._L_no_slack_fun(self._sol["x"], self.par_all_val))
        self._iters = stats["iter_count"]
        if not self.success:
            print(f"Warning: Solver nominal OCP returned status {return_status}")
        if not silent:
            print(f"{return_status}, {self._iters} iterations.")
            print(f"Solve time: {toc - tic:.3f} seconds")

        Xopt, Uopt, _, _, Thetaopt = self.extract_traj_xustheta(self._sol["x"])
        zero_cov = np.zeros((self.ocp.nx, self.ocp.nx))
        P_opt = [zero_cov.copy() for _ in range(self.ocp.N + 1)]
        return Xopt.full(), Uopt.full(), P_opt, None, None, None, None, None, None, None, Thetaopt.full()

    def set_initial_guess(self, X: np.ndarray, U: np.ndarray, Theta: np.ndarray, S_stage_slack: np.ndarray = None, S_terminal_slack: np.ndarray = None, **unused,) -> None:
        """
        Set the initial guess for the optimization problem.
        X: state trajectory of shape (nx, N+1)
        U: control trajectory of shape (nu, N)
        """
        if S_stage_slack is None:
            S_stage_slack = np.zeros((self.ocp.n_slack_stage, self.ocp.N))
        if S_terminal_slack is None:
            S_terminal_slack = np.zeros((self.ocp.n_slack_terminal,))

        self._init_guess = self._traj_to_vec_xustheta(X, U, S_stage_slack, S_terminal_slack, Theta).full().flatten()

    def set_parameter_values(self, P: np.ndarray | None) -> None:
        """
        Set the trajectory of parameter values used inside the solver.
        P should either be None or have shape (npar, N+1).
        """
        if P is None:
            return
        P_arr = np.asarray(P, dtype=float)
        if P_arr.size == 0:
            return
        if not hasattr(self, "_Par_prob_val"):
            self._Par_prob_val = np.zeros((self.ocp.npar, self.ocp.N + 1))
        expected_shape = self._Par_prob_val.shape
        if P_arr.shape != expected_shape:
            raise ValueError(f"Parameter values must have shape {expected_shape}, got {P_arr.shape}")
        self._Par_prob_val[:] = P_arr
        self.ocp.par_values = P_arr
    
    def get_optimal_trajectory(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the optimal state and control trajectory after solve() has been called.
        Returns state and control trajectory as arrays of shape (nx, N+1) and (nu, N).
        """
        if self._sol is None:
            raise RuntimeError("No solution available. Call solve() first.")
        Xopt, Uopt = self._extract_traj(self._sol["x"])
        Thetaopt = self._extract_theta(self._sol["x"])
        return Xopt.full(), Uopt.full(), Thetaopt.full()
    
    def set_backoffs(self, backoff_stage: np.ndarray, backoff_terminal: np.ndarray) -> None:
        """
        Set the backoff values for parametric upper bounds on constraints.
        backoff_stage: backoff for stage constraints of shape (n_stage_constr, N)
        backoff_terminal: backoff for terminal constraints of shape (n_terminal_constr,)
        """
        self._constr_ub = self._constr_ub_eval(backoff_stage, backoff_terminal).full().flatten()

    def set_nominal_reference(self, y_bar: np.ndarray | None) -> None:
        """Set reference values used for regularization"""
        if y_bar is None:
            return
        y_bar_arr = np.asarray(y_bar, dtype=float).flatten()
        if y_bar_arr.size == 0:
            return
        if y_bar_arr.shape[0] != self._nominal_ref_val.shape[0]:
            raise ValueError(f"Nominal reference must have length {self._nominal_ref_val.shape[0]}, got {y_bar_arr.shape[0]}")
        self._nominal_ref_val[:] = y_bar_arr

    def set_gradient_correction(self, c: np.ndarray) -> None:
        """
        Set the gradient correction term for the objective used in the SIRO and Riccati-ZORO algorithms
        c: gradient correction vector of shape (nx*(N+1) + nu*N,)
                sorted corresponding to [x0, u0, x1, u1, ..., xN]
        """
        self._grad_cor_val[:] = c

    def get_inequality_multipliers_as_vec(self) -> np.ndarray:
        if self._sol is None:
            raise RuntimeError("No solution available. Call solve() first.")
        lam_g = self._sol["lam_g"].full().flatten()
        mu = lam_g[self._g_idx_backoff]
        return mu
    
    def get_inequality_multipliers(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the inequality multipliers for stage and terminal constraints.
        Returns:
            mu_stage: multipliers for stage constraints of shape (n_stage_constr, N)
            mu_terminal: multipliers for terminal constraints of shape (n_terminal_constr,)
        """
        mu = self.get_inequality_multipliers_as_vec()
        mu_stage = mu[:self.ocp.n_stage_constr * self.ocp.N].reshape((self.ocp.n_stage_constr, self.ocp.N), order="F")
        mu_terminal = mu[self.ocp.n_stage_constr * self.ocp.N:]
        return mu_stage,  mu_terminal

    def par_prob_val_as_vec(self) -> np.ndarray:
        return self._partraj_to_vec(self._Par_prob_val).full().flatten()

    @property
    def par_all_val(self) -> np.ndarray:
        return (
            self._par_all_to_vec(
            self.par_prob_val_as_vec(),
            self._grad_cor_val,
            self._nominal_ref_val,
        ).full().flatten())

    def get_decision_vector(self) -> np.ndarray:
        if self._sol is None:
            raise RuntimeError("No solution available. Call solve() first.")
        return self._sol["x"].full().flatten()

    def get_std_list(self, **unused):
        """Return zero standard deviations for the nominal solution."""
        return np.zeros(self.ocp.N + 1)
    
def _extract_ipopt_time(stats: dict, fallback: float) -> float:
    for key in ("t_wall_total", "t_wall_solver", "t_wall_mainloop"):
        value = stats.get(key)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
    return float(fallback)
