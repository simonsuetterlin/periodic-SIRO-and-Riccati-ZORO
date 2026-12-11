import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import casadi as ca
import matplotlib as mpl
import numpy as np
from scipy.stats import norm

mpl.rcParams.update({"font.family": "serif"})

from src.solver_nominal_ocp import OcpDescription, OptionsSolver, SolverNominalOcp
from src.utils import solve_periodic_adjoint, symmToVec, vecToSymm
from src.visualizations_general import style_legend

class RiccatiConstraintCost(Enum):
    NONE = auto()
    HESSIAN_LOG = auto()
    LAGRANGE_MULTIPLIERS = auto()       # -> SIRO


@dataclass
class OptionsRiccatiZoro:
    max_iter: int = 50
    convtol: float = 1e-4 # convergence tolerance, on norm of step in nominal trajectory
    backoff_eps: float= 1e-4  # eval backoff squareroot as sqrt(beta + backoff_eps)
    gradient_correction: bool = True 
    compute_riccati: bool = True 
    riccati_only_use_const_cost: bool = False # use the constant cost matrices defined in OcpDescription
    riccati_add_const_cost: bool = False # add the constant costs to the nonconstant costs or just use constant costs
    riccati_min_control_weight: float = 1e-6
    riccati_constraint_cost: RiccatiConstraintCost = RiccatiConstraintCost.NONE # type of cost assigned to backoffs in Riccati recursion
    opts_nlpsol: dict = field(default_factory=dict)  # options passed to casadi.nlpsol
    riccati_step_regu: float = 0.0  # regularization damping the the riccati step
    nominal_step_regu: float = 0.0  # regularization of the nominal step around previous solution
    convtol_inner_riccati: float = 1e-6

    violation_probability: float = 0.1
    periodic: bool = True
    periodic_riccati_solver: str = "iterative"
    periodic_riccati_max_iter: int = 50
    periodic_riccati_convtol: float = 1e-6
    periodic_covariance_solver: str = "iterative"
    periodic_covariance_max_iter: int = 50
    periodic_covariance_convtol: float = 1e-6
    riccati_constraint_uncertainty_scale: float = 1.0
    riccati_objective_uncertainty_scale: float = 1.0
    cost_std_smoothing: float = 0.0
    smooth_eps: float = 1
    plot_periodic_riccati_trajectories: bool = False
    show_periodic_riccati_plots: bool = True
    record_iteration_history: bool = False
    record_iteration: int | None = None


class SolverRiccatiZoro:
    """
    Riccati-ZORO solver for uncertain OCPs.
    This class also implements ZORO and SIRO as a special case.
    All methods can be run with or without gradient correction.
    """
    def __init__(self, ocp: OcpDescription, X0, P0, options: OptionsRiccatiZoro = OptionsRiccatiZoro()):
        self.ocp = ocp
        self.options = options
        self.success = False
        self.X0 = X0
        self.P0 = P0
        self.model = self.solver_info_str()
        self._sol = None
        self._init_guess = 0
        self._kfb_vec_traj_val = 0
        self._newton_fun_counter = 0
        self.dXnom_norm_hist = []
        self.dUnom_norm_hist = []
        self.dTheta_norm_hist = []
        self.ipopt_time = 0.0
        self.solve_time = 0.0
        self.periodic_riccati_solve_times = []
        self.periodic_riccati_iteration_counts = []
        self.periodic_riccati_converged_flags = []
        self._periodic_riccati_history: dict[str, Any] | None = None
        self._periodic_riccati_history_outer: list[dict[str, Any]] = []
        self.siro_iteration_history: list[dict[str, Any]] = []
        self._build_solver()

    def _build_solver(self) -> None:
        # build Nominal OCP
        self._solver_nominal = SolverNominalOcp(
            self.ocp,
            model="nominal",
            periodic=self.options.periodic,
            X0=self.X0,
            nominal_step_regu=self.options.nominal_step_regu,
            options=OptionsSolver(opts_nlpsol=self.options.opts_nlpsol),
        )

        X = self._solver_nominal._X
        U = self._solver_nominal._U
        Theta = self._solver_nominal._Theta
        traj_xu_vec = self._solver_nominal._decvar_xu_vec
        Par_prob = self._solver_nominal._Par_prob
        par_prob_vec = self._solver_nominal._partraj_to_vec(Par_prob)

        # build uncertainy propagation functions
        # covariance dynamics
        # due to symmetry of P, we only need the lower triangular part
        pvec = ca.SX.sym("pvec", int(self.ocp.nx*(self.ocp.nx+1)/2))
        pvec_traj = ca.SX.sym("pvec_traj", int(self.ocp.nx*(self.ocp.nx+1)/2), self.ocp.N+1)
        p = vecToSymm(pvec, self.ocp.nx)
        kfb_vec = ca.SX.sym("kfb_vec", self.ocp.nu * self.ocp.nx)  # feedback gain as vector
        kfb = ca.reshape(kfb_vec, (self.ocp.nu, self.ocp.nx))
        sigma_k_vec = ca.SX.sym("sigma_k_vec", self.ocp.nw * self.ocp.nw)
        sigma_k = ca.reshape(sigma_k_vec, self.ocp.nw, self.ocp.nw)

        A = ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.x)
        B = ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.u)
        Gamma = ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.w)
        Acl = A + B @ kfb  # closed loop A matrix
        p_next = Acl @ p @ Acl.T + Gamma @ sigma_k @ Gamma.T
        p_next_vec = symmToVec(p_next)

        dyn_ellipsoid = ca.Function("dyn_ellipsoid", [pvec, self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.w, kfb_vec, self.ocp.theta, self.ocp.par, sigma_k_vec], [p_next_vec]) 

        kfb_vec_traj = ca.SX.sym("kfb_vec_traj", self.ocp.nu * self.ocp.nx, self.ocp.N)  # feedback gain as vector for all stages
        sigma_vec_traj = ca.SX.sym("sigma_vec_traj", self.ocp.nw * self.ocp.nw, self.ocp.N)
        X_prev = ca.SX.sym("X_prev", self.ocp.nx, self.ocp.N)
        X_next = ca.SX.sym("X_next", self.ocp.nx, self.ocp.N)
        dyn_ellipsoid_mapaccum = dyn_ellipsoid.mapaccum(self.ocp.N)
        p_traj_elim = dyn_ellipsoid_mapaccum(pvec, X_prev, X_next, U, 0, kfb_vec_traj, ca.repmat(Theta, 1, self.ocp.N), Par_prob[:, :-1], sigma_vec_traj)
        p_traj_elim = ca.horzcat(pvec, p_traj_elim)
        self.eval_dyn_ellipsoid = ca.Function("eval_dyn_ellipsoid", [pvec, X_prev, X_next, U, kfb_vec_traj, Theta, Par_prob[:, :-1], sigma_vec_traj], [p_traj_elim])
        self.eval_sigma_vec_traj = ca.Function("eval_sigma_vec_traj", [self.ocp.theta], [self.ocp.sigma_vec_traj(self.ocp.theta)])

        # constraints and backoffs
        constr_stage_expr = ca.substitute(self.ocp.constr_stage_expr, self.ocp.slack_stage, 0)
        stage_constr_func = ca.Function("stage_constr", [self.ocp.x, self.ocp.u, self.ocp.theta, self.ocp.par], [constr_stage_expr])
        self._stage_constr_map = stage_constr_func.map(self.ocp.N)
        constr_terminal_expr = ca.substitute(self.ocp.constr_terminal_expr, self.ocp.slack_terminal, 0)
        self._term_constr_func = ca.Function("terminal_constr", [self.ocp.x, self.ocp.theta, self.ocp.par], [constr_terminal_expr])
        backoff_factor = norm.ppf(1 - self.options.violation_probability)

        # stage backoffs
        constr_jac = ca.jacobian(constr_stage_expr, self.ocp.x)
        # if we use feedback, u depends on x, so it is also uncertain and control constraints need to be tightened
        constr_jac += ca.jacobian(constr_stage_expr, self.ocp.u) @ kfb

        # square of backoff ("variance in constraint direction"), computed for each scalar constraint separately
        beta = ca.veccat(*[constr_jac[i,:] @ p @ constr_jac[i,:].T for i in range(self.ocp.n_stage_constr)])
        backoff_stage_expr = backoff_factor * ca.sqrt(beta + self.options.backoff_eps)

        backoff_stage_func = ca.Function("backoff_stage", [self.ocp.x, self.ocp.u, pvec, self.ocp.w, kfb_vec, self.ocp.theta, self.ocp.par], [backoff_stage_expr])
        self.eval_backoff_stage = backoff_stage_func.map(self.ocp.N)

        # terminal
        constr_jac_N = ca.jacobian(self.ocp.constr_terminal_expr, self.ocp.x)

        beta_N = ca.veccat(*[constr_jac_N[i,:] @ p @ constr_jac_N[i,:].T for i in range(self.ocp.n_terminal_constr)])
        backoff_terminal_expr = backoff_factor * ca.sqrt(beta_N + self.options.backoff_eps)
        self.eval_backoff_terminal = ca.Function("backoff_terminal", [self.ocp.x, self.ocp.theta, pvec, self.ocp.w, self.ocp.par], [backoff_terminal_expr])

        # heuristic shadow cost assigned to constraints, informing the Riccati recursion about constraint vicinity
        z = ca.SX.sym("z")  # symbol for single constraint function value
        log_tau = 1
        if self.options.riccati_constraint_cost == RiccatiConstraintCost.HESSIAN_LOG:
            shadow_cost = ca.hessian(-log_tau * ca.log(-z), z)[0] # expectation of 2nd order taylor of log barrier
        else:
            shadow_cost = ca.SX(0)  # to make sure it's defined
        shadow_cost_heuristic = ca.Function("shadow_cost_heuristic", [z], [shadow_cost])

        mu_stage = ca.SX.sym("mu_stage", self.ocp.n_stage_constr)
        mu_terminal = ca.SX.sym("mu_terminal", self.ocp.n_terminal_constr)

        backoff_stage = ca.SX.sym("backoff_stage", self.ocp.n_stage_constr)
        backoff_terminal = ca.SX.sym("backoff_terminal", self.ocp.n_terminal_constr)

        if self.options.riccati_constraint_cost == RiccatiConstraintCost.HESSIAN_LOG:
            eta_stage_expr = shadow_cost_heuristic(constr_stage_expr) * self.ocp.weight_constr_unc_stage
            eta_terminal_expr = shadow_cost_heuristic(constr_terminal_expr) * self.ocp.weight_constr_unc_terminal
        elif self.options.riccati_constraint_cost == RiccatiConstraintCost.LAGRANGE_MULTIPLIERS:
            eta_stage_expr = self.mu_to_eta(mu_stage, backoff_stage, backoff_factor)
            eta_terminal_expr = self.mu_to_eta(mu_terminal, backoff_terminal, backoff_factor)
        else:
            eta_stage_expr = ca.SX.zeros(self.ocp.n_stage_constr)
            eta_terminal_expr = ca.SX.zeros(self.ocp.n_terminal_constr)

        self.eval_eta_stage = ca.Function("eval_eta_stage", [self.ocp.x, self.ocp.u, backoff_stage, mu_stage, self.ocp.theta, self.ocp.par], [eta_stage_expr])
        self.eval_eta_terminal = ca.Function("eval_eta_terminal", [self.ocp.x, backoff_terminal, mu_terminal, self.ocp.theta, self.ocp.par], [eta_terminal_expr])

        # Riccati recursion
        self.set_constant_feedback_gain(self.ocp.state_feedback_gain)
        eta_k = ca.SX.sym("eta", self.ocp.n_stage_constr)
        eta_N = ca.SX.sym("eta_N", self.ocp.n_terminal_constr)

        # Cost matrices for riccati
        C_k = ca.SX(self.ocp.nx + self.ocp.nu, self.ocp.nx + self.ocp.nu)
        C_N = ca.SX(self.ocp.nx, self.ocp.nx)

        C_k[self.ocp.nx:, self.ocp.nx:] += self.options.riccati_min_control_weight * ca.SX.eye(self.ocp.nu)
        
        if self.options.riccati_only_use_const_cost or self.options.riccati_add_const_cost:
            obj_scale = self.options.riccati_objective_uncertainty_scale
            C_k[:self.ocp.nx, :self.ocp.nx] += obj_scale * self.ocp.cost_uncertainty_Q_stage
            C_k[self.ocp.nx:, self.ocp.nx:] += obj_scale * self.ocp.cost_uncertainty_R
            C_k[self.ocp.nx:, :self.ocp.nx] += obj_scale * self.ocp.cost_uncertainty_S
            C_k[:self.ocp.nx, self.ocp.nx:] += obj_scale * self.ocp.cost_uncertainty_S.T
            C_N += obj_scale * self.ocp.cost_uncertainty_Q_terminal
    
        # components of C_k that are directly on the objective, i.e., without constraints
        C_k_obj = C_k + 0
        C_N_obj = C_N + 0

        if not self.options.riccati_only_use_const_cost:
            for i in range(self.ocp.n_stage_constr):
                h_i = self.ocp.constr_stage_expr[i]
                grad_h_i = ca.gradient(h_i, ca.veccat(self.ocp.x, self.ocp.u))
                C_k += self.options.riccati_constraint_uncertainty_scale * eta_k[i] * grad_h_i @ grad_h_i.T
            for i in range(self.ocp.n_terminal_constr):
                h_i = self.ocp.constr_terminal_expr[i]
                grad_h_i = ca.gradient(h_i, self.ocp.x)
                C_N += self.options.riccati_constraint_uncertainty_scale * eta_N[i] * grad_h_i @ grad_h_i.T
        

        self.C_k_func = ca.Function("C_k_func", [self.ocp.x, self.ocp.u, eta_k, self.ocp.theta, self.ocp.par], [C_k])
        self.C_N_func = ca.Function("C_N_func", [self.ocp.x, self.ocp.theta, eta_N, self.ocp.par], [C_N])

        joint_map = ca.vertcat(ca.SX.eye(self.ocp.nx), kfb)
        covariance_cost_matrix = joint_map.T @ C_k @ joint_map
        self.eval_covariance_cost_matrix = ca.Function("eval_covariance_cost_matrix", [self.ocp.x, self.ocp.u, eta_k, kfb_vec, self.ocp.theta, self.ocp.par], [covariance_cost_matrix],)
        self.eval_closed_loop_matrix = ca.Function("eval_closed_loop_matrix", [self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.w, kfb_vec, self.ocp.theta, self.ocp.par], [Acl],)

        Q = C_k[:self.ocp.nx, :self.ocp.nx]
        S = C_k[self.ocp.nx:, :self.ocp.nx]
        R = C_k[self.ocp.nx:, self.ocp.nx:]
        Q_N = self.C_N_func(X[:,-1], Theta, eta_N, Par_prob[:, -1])

        Eta_stages = ca.SX.sym("Eta", self.ocp.n_stage_constr, self.ocp.N)
        V_vec = ca.SX.sym("V_vec", int(self.ocp.nx*(self.ocp.nx+1)/2))  # value function hessian
        V = vecToSymm(V_vec, self.ocp.nx)

        K_ricc_vec_bar = ca.SX.sym("K_ricc_vec_bar", self.ocp.nu * self.ocp.nx)
        K_ricc_bar = ca.reshape(K_ricc_vec_bar, (self.ocp.nu, self.ocp.nx))
        K_ricc_bar_vec_traj = ca.SX.sym("kfb_bar_vec_traj", self.ocp.nu * self.ocp.nx, self.ocp.N)
        alpha = self.options.riccati_step_regu
        # Include alpha * ||u - K_bar x||^2 in all three quadratic blocks.
        R_tilde = R + B.T @ V @ B + alpha * ca.SX.eye(self.ocp.nu)
        S_tilde = S + B.T @ V @ A - alpha * K_ricc_bar
        Q_tilde = Q + A.T @ V @ A + alpha * K_ricc_bar.T @ K_ricc_bar

        K_ricc = -ca.solve(R_tilde, S_tilde)
        V_next = Q_tilde + S_tilde.T @ K_ricc
        V_next_vec = symmToVec(V_next)
        K_ricc_vec = ca.reshape(K_ricc, (self.ocp.nu * self.ocp.nx, 1))
        self.riccati_step = ca.Function("riccati_step", [V_vec, self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.w, eta_k, self.ocp.theta, self.ocp.par, K_ricc_vec_bar], [V_next_vec, K_ricc_vec],)

        riccati_step_mapaccum = self.riccati_step.mapaccum(self.ocp.N)
        _, K_ricc_vec_traj = riccati_step_mapaccum(symmToVec(Q_N), X[:,-2::-1], X[:, -1:0:-1], U[:,::-1], 0, Eta_stages[:,::-1], ca.repmat(Theta, 1, self.ocp.N), Par_prob[:, -2::-1], K_ricc_bar_vec_traj[:,::-1],)
        K_ricc_vec_traj = K_ricc_vec_traj[:,::-1]   # reverse because we solved backwards


        self.eval_riccati = ca.Function("eval_riccati", [X, U, Eta_stages, eta_N, Theta, Par_prob, K_ricc_bar_vec_traj], [K_ricc_vec_traj])

        # ******************************
        # construct gradient correction
        # ******************************

        # some variables for the inequality constraint multipliers
        mu_stages = ca.SX.sym("mu_stages", Eta_stages.shape[0], Eta_stages.shape[1])  # adjoint variable for backoffs
        mu_N = ca.SX.sym("mu_N", eta_N.shape[0])  # adjoint variable for backoffs
        mu_vec = ca.veccat(mu_stages, mu_N)

        # Direct uncertainty objective F(y, K), excluding constraint terms.
        obj_unc_stage_expr = ca.trace(C_k_obj @ ca.blockcat([[p, p @ kfb.T], [kfb @ p, kfb @ p @ kfb.T]]))
        obj_unc_stage_func = ca.Function("obj_unc_stage", [self.ocp.x, self.ocp.u, self.ocp.w, pvec, kfb_vec, self.ocp.theta, self.ocp.par], [obj_unc_stage_expr])
        obj_unc_stage_map = obj_unc_stage_func.map(self.ocp.N)
        obj_unc_terminal_expr = ca.trace(C_N_obj @ vecToSymm(pvec_traj[:,-1], self.ocp.nx))
        obj_unc = (ca.sum2(obj_unc_stage_map(X[:,:-1], U, 0, pvec_traj[:,:-1], kfb_vec_traj, ca.repmat(Theta, 1, self.ocp.N), Par_prob[:, :-1])) + obj_unc_terminal_expr)
        obj_unc_func = ca.Function("obj_unc", [traj_xu_vec, pvec_traj, kfb_vec_traj, Theta, par_prob_vec], [obj_unc])

        # backoffs as a large vector
        backoffs_stage_expr = self.eval_backoff_stage(X[:,:-1], U, pvec_traj[:,:-1], 0, kfb_vec_traj, ca.repmat(Theta, 1, self.ocp.N), Par_prob[:, :-1])
        backoffs_terminal_expr = self.eval_backoff_terminal(X[:, -1], Theta, pvec_traj[:,-1], 0, Par_prob[:, -1])
        backoffs_vec_expr = ca.veccat(backoffs_stage_expr, backoffs_terminal_expr)
        backoffs_vec_func = ca.Function("eval_backoffs", [traj_xu_vec, pvec_traj, kfb_vec_traj, Theta, par_prob_vec], [backoffs_vec_expr])
        
        # Feedback gains as function of nominal trajectory etc.
        # In the Riccati for SIRO, we have eta = mu_to_eta(mu, backoff, backoff_factor), such that we need a variable for the current backoff
        backoffs_stage_var = ca.SX.sym("backoff_stage_var", backoffs_stage_expr.shape[0], backoffs_stage_expr.shape[1])
        backoffs_terminal_var = ca.SX.sym("backoff_terminal_var", backoffs_terminal_expr.shape[0])
        backoffs_vec_var = ca.veccat(backoffs_stage_var, backoffs_terminal_var)

        # Constraint weights in the Riccati recursion
        Eta_stages_elim = self.eval_eta_stage( X[:,:-1], U, backoffs_stage_var, mu_stages, Theta, Par_prob[:, :-1])
        eta_N_elim = self.eval_eta_terminal( X[:,-1], backoffs_terminal_var, mu_N, Theta, Par_prob[:, -1])

        if self.options.compute_riccati:
            # feedback gains as a function of nominal trajectory etc via Riccati
            kfb_vec_traj_eliminated = self.eval_riccati(X, U, Eta_stages_elim, eta_N_elim, Theta, Par_prob[:, :], K_ricc_bar_vec_traj)
        else:
            kfb_vec_traj_eliminated = self._kfb_vec_traj_val

        # ellipsoids eliminated as a function of nominal trajectory etc and *Feedback gains*
        pvec_traj_of_kfb = self.eval_dyn_ellipsoid(pvec_traj[:,0], X[:,:-1], X[:, 1:], U, kfb_vec_traj, Theta, Par_prob[:, :-1], sigma_vec_traj)
        # as above, but feedback gains are also eliminated
        pvec_traj_eliminated = self.eval_dyn_ellipsoid(pvec_traj[:,0], X[:,:-1], X[:, 1:], U, kfb_vec_traj_eliminated, Theta, Par_prob[:, :-1], sigma_vec_traj)

        # Build Lagrangian contribution
        if self.options.compute_riccati and self.options.riccati_constraint_cost == RiccatiConstraintCost.LAGRANGE_MULTIPLIERS or not self.options.compute_riccati:
            # For SIRO and ZORO, differentiate covariance propagation with gains held fixed.
            # Lagr = F(y, K) + \mu^\top b(y, K)
            lagrange_term = obj_unc_func(traj_xu_vec, pvec_traj_of_kfb, kfb_vec_traj, Theta, par_prob_vec)
            lagrange_term += mu_vec.T @ backoffs_vec_func(traj_xu_vec, pvec_traj_of_kfb, kfb_vec_traj, Theta, par_prob_vec)

        else:
            # For the optional Riccati-ZORO correction, differentiate through the Riccati recursion.
            # Lagr = F(y, K(y)) + \mu^\top b(y, K(y))
            lagrange_term = obj_unc_func(traj_xu_vec, pvec_traj_eliminated, kfb_vec_traj_eliminated, Theta, par_prob_vec)
            lagrange_term += mu_vec.T @ backoffs_vec_func(traj_xu_vec, pvec_traj_eliminated, kfb_vec_traj_eliminated, Theta, par_prob_vec)

        # compute gradient
        gradcor_prelim = ca.Function("dLag_dy", [traj_xu_vec, pvec_traj[:,0], kfb_vec_traj, mu_vec, backoffs_vec_var, Theta, par_prob_vec, sigma_vec_traj, K_ricc_bar_vec_traj,], [ca.gradient(lagrange_term, traj_xu_vec)],)
        # Substitute the feedback gains after differentiation.
        gradient_correction = gradcor_prelim(traj_xu_vec, pvec_traj[:,0], kfb_vec_traj_eliminated, mu_vec, backoffs_vec_var, Theta, par_prob_vec, sigma_vec_traj, K_ricc_bar_vec_traj,)
        self.eval_gradient_correction = ca.Function("eval_gradient_correction", [traj_xu_vec, pvec_traj[:,0], mu_vec, backoffs_vec_var, Theta, par_prob_vec, sigma_vec_traj, K_ricc_bar_vec_traj,], [gradient_correction],)

        lambda_vec_traj = ca.SX.sym("lambda_vec_traj", pvec_traj.shape[0], self.ocp.N + 1)
        periodic_lagrange_term = 0
        for k in range(self.ocp.N):
            P_k = vecToSymm(pvec_traj[:, k], self.ocp.nx)
            P_next = vecToSymm(pvec_traj[:, k + 1], self.ocp.nx)
            Lambda_next = vecToSymm(lambda_vec_traj[:, k + 1], self.ocp.nx)
            K_k_vec = kfb_vec_traj[:, k]
            K_k = ca.reshape(K_k_vec, self.ocp.nu, self.ocp.nx)
            C_stage = self.C_k_func(X[:, k], U[:, k], Eta_stages[:, k], Theta, Par_prob[:, k],)
            joint_map_k = ca.vertcat(ca.SX.eye(self.ocp.nx), K_k)
            joint_covariance = joint_map_k @ P_k @ joint_map_k.T
            p_next_k = vecToSymm(dyn_ellipsoid(pvec_traj[:, k], X[:, k], X[:, k + 1], U[:, k], 0, K_k_vec, Theta, Par_prob[:, k], sigma_vec_traj[:, k],), self.ocp.nx,)
            periodic_lagrange_term += ca.trace(C_stage @ joint_covariance)
            periodic_lagrange_term += ca.trace(Lambda_next.T @ (p_next_k - P_next))

        self.eval_periodic_gradient_correction = ca.Function("eval_periodic_gradient_correction", [traj_xu_vec, pvec_traj, kfb_vec_traj, Eta_stages, lambda_vec_traj, Theta, par_prob_vec, sigma_vec_traj], [ca.gradient(periodic_lagrange_term, traj_xu_vec)],)


    def solve(self):
        self.success = False
        print("---------------------------------------")
        print(self.solver_info_str())
        tic = time.perf_counter()
        self.dXnom_norm_hist = []
        self.dUnom_norm_hist = []
        self.dTheta_norm_hist = []
        self._periodic_riccati_history_outer = []
        self.periodic_riccati_solve_times = []
        self.periodic_riccati_iteration_counts = []
        self.periodic_riccati_converged_flags = []
        self.siro_iteration_history = []

        backoff_stage = np.sqrt(self.options.backoff_eps) * np.ones((self.ocp.n_stage_constr, self.ocp.N))
        backoff_terminal = np.sqrt(self.options.backoff_eps) * np.ones(self.ocp.n_terminal_constr)

        # Initialize with an untightened solve followed by an initially tightened solve.

        Xnom, Unom, Theta = self.initialize_to_nominal(
            backoff_stage=backoff_stage,
            backoff_terminal=backoff_terminal,
        )
        self.ipopt_time = float(getattr(self._solver_nominal, "ipopt_time", 0.0))
        y_bar = self._solver_nominal.get_decision_vector()

        P0_current = self.P0 if self.P0 is not None else np.zeros((self.ocp.nx, self.ocp.nx))
        kfb_vec_traj = self._kfb_vec_traj_val

        converged = False
        objective_value = float(self._solver_nominal.objective_value)
        for i in range(self.options.max_iter):
            print(f"{self.solver_info_str()} iteration {i+1}")
            objective_value = float(self._solver_nominal.objective_value)
            sigma_vec_traj = self._sigma_mats_to_vec_traj(Theta)

            # multipliers only needed for gradient correction or LAGRANGE_MULTIPLIERS riccati cost
            mu_stages, mu_N = self._solver_nominal.get_inequality_multipliers()
            

            kfb_vec_traj_old = kfb_vec_traj + 0
            # compute feedback gain for current nominal trajectory
            if self.options.compute_riccati:
                # compute backoff weights for Riccati
                eta_stages = self.eval_eta_stage(Xnom[:,:-1], Unom, backoff_stage, mu_stages, Theta, self._solver_nominal._Par_prob_val[:,:-1] ).full()
                eta_N = self.eval_eta_terminal(Xnom[:,-1], backoff_terminal, mu_N, Theta, self._solver_nominal._Par_prob_val[:,-1] ).full()
                eta_stages_riccati = np.array(eta_stages, dtype=float, copy=True)

                if self.options.periodic:
                    terminal_covariance_cost = self.C_N_func(Xnom[:, -1], Theta, eta_N, self._solver_nominal._Par_prob_val[:, -1],)
                    if self.options.gradient_correction and np.linalg.norm(terminal_covariance_cost.full(), ord=np.inf) > 1e-12:
                        raise ValueError("Periodic SIRO with gradient correction does not support a nonzero terminal uncertainty cost.")
                    riccati_tic = time.perf_counter()
                    if self.options.periodic_riccati_solver == "iterative":
                        kfb_vec_traj = self._compute_periodic_feedback_iteratively(Xnom, Unom, eta_stages, Theta, self._solver_nominal._Par_prob_val, kfb_vec_traj_old)
                        hist = self.get_periodic_riccati_history()
                        if hist is not None:
                            self._periodic_riccati_history_outer.append(
                                {
                                    "outer_iter": i + 1,
                                    "iterations": np.array(hist["iterations"], copy=True),
                                    "V0": np.array(hist["V0"], copy=True),
                                    "K": np.array(hist["K"], copy=True),
                                    "delta_V0_inf": np.array(hist["delta_V0_inf"], copy=True),
                                    "delta_K_inf": np.array(hist["delta_K_inf"], copy=True),
                                    "tol": float(hist["tol"]),
                                    "converged": bool(hist["converged"]),
                                }
                            )
                    elif self.options.periodic_riccati_solver == "newton":
                        kfb_vec_traj = self._compute_periodic_feedback_newton(Xnom, Unom, eta_stages, Theta, self._solver_nominal._Par_prob_val, kfb_vec_traj_old)
                        hist = self.get_periodic_riccati_history()
                    else:
                        raise ValueError("Periodic Riccati solver type not available!")
                    riccati_time = time.perf_counter() - riccati_tic
                    self.periodic_riccati_solve_times.append(float(riccati_time))
                    if hist is not None:
                        self.periodic_riccati_iteration_counts.append(int(len(hist["iterations"])))
                        self.periodic_riccati_converged_flags.append(bool(hist["converged"]))
                    print(f"Periodic Riccati {self.options.periodic_riccati_solver} solve time: {riccati_time:.6f} seconds")
                else:
                    kfb_vec_traj = self.eval_riccati(Xnom, Unom, eta_stages, eta_N, Theta, self._solver_nominal._Par_prob_val, kfb_vec_traj_old)

            # covariance subproblem for fixed feedback gains
            if self.options.periodic:
                P0_used, p_traj = self._solve_periodic_covariance(Xnom, Unom, Theta, self._solver_nominal._Par_prob_val, kfb_vec_traj, sigma_vec_traj, P0_current)
                P0_current = P0_used
            else:
                P0_used = P0_current
                p_traj = self._propagate_covariance_trajectory(P0_used, Xnom, Unom, Theta, self._solver_nominal._Par_prob_val, kfb_vec_traj, sigma_vec_traj)

            p0_vec = symmToVec(P0_used)
            # compute backoffs
            backoff_stage = self.eval_backoff_stage(Xnom[:,:-1], Unom, p_traj[:,:-1], 0, kfb_vec_traj, ca.repmat(Theta, 1, self.ocp.N), self._solver_nominal._Par_prob_val[:,:-1])
            backoff_terminal = self.eval_backoff_terminal(Xnom[:, -1], Theta, p_traj[:,-1], 0, self._solver_nominal._Par_prob_val[:,-1])

            # set backoffs
            self._solver_nominal.set_backoffs(backoff_stage.full(), backoff_terminal.full())
            
            # set gradient correction
            mu = self._solver_nominal.get_inequality_multipliers_as_vec()
            if self.options.gradient_correction:
                if self.options.periodic and self.options.riccati_constraint_cost == RiccatiConstraintCost.LAGRANGE_MULTIPLIERS:
                    lambda_vec_traj = self._solve_periodic_covariance_adjoint(Xnom, Unom, eta_stages_riccati, Theta, self._solver_nominal._Par_prob_val, kfb_vec_traj,)
                    grad_corr = self.eval_periodic_gradient_correction(self._solver_nominal._traj_to_vec(Xnom, Unom), p_traj, kfb_vec_traj, eta_stages_riccati, lambda_vec_traj, Theta, self._solver_nominal.par_prob_val_as_vec(), sigma_vec_traj,)
                else:
                    bo_vec = ca.veccat(backoff_stage, backoff_terminal).full().flatten()
                    grad_corr = self.eval_gradient_correction(self._solver_nominal._traj_to_vec(Xnom, Unom), p0_vec, mu, bo_vec, Theta, self._solver_nominal.par_prob_val_as_vec(), sigma_vec_traj, kfb_vec_traj_old,)
                self._solver_nominal.set_gradient_correction(grad_corr.full().flatten())
            
            # solve nominal OCP with fixed backoffs
            self._solver_nominal.set_nominal_reference(y_bar)
            self._solver_nominal.set_initial_guess(Xnom, Unom, Theta)

            sol = self._solver_nominal.solve(silent=False)
            self.ipopt_time += float(getattr(self._solver_nominal, "ipopt_time", 0.0))
            Xnom_new, Unom_new, *_, Theta_new = sol
            obj_iter = float(self._solver_nominal.objective_value)

            if not self._solver_nominal.success:
                print("Stopping because the nominal NLP did not converge.")
                break

            should_record_iteration = self.options.record_iteration_history and (self.options.record_iteration is None or i + 1 == self.options.record_iteration)
            if should_record_iteration:
                p_snapshot = np.asarray(self.Pvec_traj_to_P_list(p_traj.full()))
                kfb_array = kfb_vec_traj.full() if hasattr(kfb_vec_traj, "full") else kfb_vec_traj
                k_snapshot = np.asarray(self.Kvec_traj_to_K_list(kfb_array))
                self.siro_iteration_history.append(
                    {
                        "outer_iter": i + 1,
                        "X_riccati": np.array(Xnom, dtype=float, copy=True),
                        "Theta_riccati": np.array(Theta, dtype=float, copy=True),
                        "X_after_nominal_pass": np.array(Xnom_new, dtype=float, copy=True),
                        "Theta_after_nominal_pass": np.array(Theta_new, dtype=float, copy=True),
                        "X_previous": np.array(Xnom, dtype=float, copy=True),
                        "Theta_previous": np.array(Theta, dtype=float, copy=True),
                        "X_nominal": np.array(Xnom_new, dtype=float, copy=True),
                        "Theta_nominal": np.array(Theta_new, dtype=float, copy=True),
                        "P_riccati": p_snapshot,
                        "K_riccati": k_snapshot,
                        "objective": obj_iter,
                    }
                )

            dXnom_norm = np.linalg.norm(Xnom_new - Xnom, ord=np.inf)
            dUnom_norm = np.linalg.norm(Unom_new - Unom, ord=np.inf)
            dTheta_norm = np.linalg.norm(Theta_new - Theta, ord=np.inf)
            self.dXnom_norm_hist.append(float(dXnom_norm))
            self.dUnom_norm_hist.append(float(dUnom_norm))
            self.dTheta_norm_hist.append(float(dTheta_norm))
            converged = (dXnom_norm < self.options.convtol) and (dUnom_norm < self.options.convtol) and (dTheta_norm < self.options.convtol)
            print(f"objective={obj_iter:.10e}, dXnom_norm={dXnom_norm:.3e}, dUnom_norm={dUnom_norm:.3e}, dTheta_norm={dTheta_norm:.3e}")
            Xnom = Xnom_new + 0
            Unom = Unom_new + 0
            Theta = Theta_new
            objective_value = obj_iter
            y_bar = self._solver_nominal.get_decision_vector()
            if converged:
                self.success = True
                print(f"Converged in {i+1} iterations.")
                break

            if i + 1 == self.options.max_iter:
                break

        # Return covariances for the accepted nominal trajectory and latest gains.
        sigma_vec_traj = self._sigma_mats_to_vec_traj(Theta)
        if self.options.periodic:
            P0_current, p_traj = self._solve_periodic_covariance(
                Xnom, Unom, Theta, self._solver_nominal._Par_prob_val,
                kfb_vec_traj, sigma_vec_traj, P0_current,
            )
        else:
            p_traj = self._propagate_covariance_trajectory(
                P0_current, Xnom, Unom, Theta, self._solver_nominal._Par_prob_val,
                kfb_vec_traj, sigma_vec_traj,
            )

        if not converged and self._solver_nominal.success:
            print(f"Did not converge within {self.options.max_iter} iterations.")

        toc = time.perf_counter()
        self.solve_time = float(toc - tic)
        print(f"Solve time: {self.solve_time:.3f} seconds")
        if self.periodic_riccati_solve_times:
            riccati_times = np.asarray(self.periodic_riccati_solve_times, dtype=float)
            converged_flags = np.asarray(self.periodic_riccati_converged_flags, dtype=bool)
            converged_times = riccati_times[converged_flags] if converged_flags.size == riccati_times.size else riccati_times
            if converged_times.size:
                mean_time = float(np.mean(converged_times))
                std_time = float(np.std(converged_times))
                time_summary = f"mean={mean_time:.6f} s, std={std_time:.6f} s"
            else:
                time_summary = "mean=nan s, std=nan s"
            counts = np.asarray(self.periodic_riccati_iteration_counts, dtype=float)
            converged_counts = counts[converged_flags] if converged_flags.size == counts.size else counts
            if converged_counts.size:
                mean_count = float(np.mean(converged_counts))
                std_count = float(np.std(converged_counts))
                count_summary = f", inner iterations mean={mean_count:.2f}, std={std_count:.2f}"
            else:
                count_summary = ""
            n_converged = int(np.sum(self.periodic_riccati_converged_flags))
            print(
                f"Periodic Riccati {self.options.periodic_riccati_solver} timing over "
                f"{riccati_times.size} outer iterations: {time_summary} "
                f"over converged solves{count_summary}, "
                f"converged solves={n_converged}/{riccati_times.size}"
            )

        self.objective_value = objective_value

        self._kfb_vec_traj_val = kfb_vec_traj + 0

        # update periodic initial uncertainty
        if self.options.periodic:
            self.P0 = P0_current

        # extract P trajectory
        P = self.Pvec_traj_to_P_list(p_traj.full())
        K = self.Kvec_traj_to_K_list(self._kfb_vec_traj_val)

        if self.options.plot_periodic_riccati_trajectories and self.options.periodic and self.options.periodic_riccati_solver == "iterative":
            self.plot_periodic_riccati_trajectories(show=self.options.show_periodic_riccati_plots)
        
        return Xnom, Unom, P, K, None, None, None, None, None, None, Theta
    
    def initialize_to_nominal(self, backoff_stage: np.ndarray = 0, backoff_terminal: np.ndarray = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Initialize the tightened problem from the untightened nominal solution."""
        # Find nominal solution without backoffs
        self._solver_nominal.set_gradient_correction(0)
        self._solver_nominal.set_backoffs(0, 0)
        self._solver_nominal.solve(silent=False)
        Xopt, Uopt, Thetaopt = self._solver_nominal.get_optimal_trajectory()

        # Then warm-start the initially tightened problem from that solution.
        self._solver_nominal.set_initial_guess(Xopt, Uopt, Thetaopt)
        self._solver_nominal.set_backoffs(backoff_stage, backoff_terminal)
        self._solver_nominal.solve(silent=False)
        Xopt, Uopt, Thetaopt = self._solver_nominal.get_optimal_trajectory()
        return Xopt, Uopt, Thetaopt

    def _apply_cost_std_smoothing(self, std):
        if self.options.riccati_constraint_cost == RiccatiConstraintCost.LAGRANGE_MULTIPLIERS:
            return std + self.options.cost_std_smoothing
        return std
 
    def set_initial_guess(self, X: np.ndarray, U: np.ndarray, Theta: np.ndarray, **unused) -> None:
        """
        Set the initial guess for the optimization problem.
        X: state trajectory of shape (nx, N+1)
        U: control trajectory of shape (nu, N)
        """
        self._solver_nominal.set_initial_guess(X, U, Theta)

    def set_parameter_values(self, P: np.ndarray) -> None:
        """
        Set the parameter trajectory for the optimization problem.
        P: parameter trajectory of shape (npar, N+1)
        """
        self._solver_nominal.set_parameter_values(P)

    def set_constant_feedback_gain(self, K: np.ndarray) -> None:
        """
        Set a constant state feedback gain for the uncertainty propagation and backoff computation.
        K: feedback gain of shape (nu, nx)
        """
        self._kfb_vec_traj_val = self.K_list_to_Kvec_traj([K]*self.ocp.N)

    def _periodic_riccati_pass(self, V_terminal: np.ndarray, Xnom: np.ndarray, Unom: np.ndarray, eta_stages: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj_old: np.ndarray, collect_K: bool = False,) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Run one full backward Riccati pass starting from V_terminal and return the resulting V0 as well as the
        optionally collected feedback gains.
        """
        K_traj = np.zeros((self.ocp.nu * self.ocp.nx, self.ocp.N)) if collect_K else None
        V_next = V_terminal

        for k in range(self.ocp.N - 1, -1, -1):
            V_vec_next = symmToVec(V_next)
            V_vec, K_vec = self.riccati_step(V_vec_next, Xnom[:, k], Xnom[:, k+1], Unom[:, k], 0, eta_stages[:, k], Theta, Par_prob[:, k], kfb_vec_traj_old[:, k])
            V_next = vecToSymm(V_vec.full(), self.ocp.nx)
            if collect_K:
                K_traj[:, k] = K_vec.full().flatten()

        return V_next, K_traj

    def _compute_periodic_feedback_iteratively(self, Xnom: np.ndarray, Unom: np.ndarray, eta_stages: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj_old: np.ndarray,) -> ca.DM:
        """
        Compute periodic feedback gains by finding the fixed point of the cyclic Riccati map.
        """
        self._periodic_riccati_history = {
            "iterations": [],
            "V0": [],
            "K": [],
            "delta_V0_inf": [],
            "delta_K_inf": [],
            "converged": False,
            "tol": float(self.options.periodic_riccati_convtol),
            "max_iter": int(self.options.periodic_riccati_max_iter),
        }

        stage0_C = self.C_k_func(Xnom[:, 0], Unom[:, 0], eta_stages[:, 0], Theta, Par_prob[:, 0])
        V0_current = stage0_C[:self.ocp.nx, :self.ocp.nx].full()
        V0_current = V0_current + np.eye(self.ocp.nx) * 1e-8
        K_current = 0

        max_iter = self.options.periodic_riccati_max_iter
        tol = self.options.periodic_riccati_convtol
        converged = False
        for j in range(max_iter):
            V0_new, K_traj_new = self._periodic_riccati_pass(V0_current, Xnom, Unom, eta_stages, Theta, Par_prob, kfb_vec_traj_old, collect_K=True)
            delta = np.linalg.norm(V0_new - V0_current, ord=np.inf)
            delta_K = np.linalg.norm(K_traj_new - K_current, ord=np.inf)
            self._periodic_riccati_history["iterations"].append(j + 1)
            self._periodic_riccati_history["V0"].append(np.array(V0_new, dtype=float, copy=True))
            self._periodic_riccati_history["K"].append(np.array(K_traj_new, dtype=float, copy=True))
            self._periodic_riccati_history["delta_V0_inf"].append(float(delta))
            self._periodic_riccati_history["delta_K_inf"].append(float(delta_K))
            V0_current = V0_new
            K_current = K_traj_new
            if delta_K < tol or delta < tol:
                converged = True
                self._periodic_riccati_history["converged"] = True
                print(f"Periodic Riccati iteration did converge after {j + 1} iterations")
                break

        if not converged:
            print(f"Periodic Riccati iteration did not converge after {max_iter} passes (|ΔV0|≈{delta:.3e}), (|ΔK|≈{delta_K:.3e})")

        _, K_traj = self._periodic_riccati_pass(V0_current, Xnom, Unom, eta_stages, Theta, Par_prob, kfb_vec_traj_old, collect_K=True)
        return K_traj

    def get_periodic_riccati_history(self) -> dict[str, Any] | None:
        """
        Return history collected by `_compute_periodic_feedback_iteratively`.
        The returned dict contains iteration-wise V0 and K trajectories.
        """
        if self._periodic_riccati_history is None:
            return None
        history = dict(self._periodic_riccati_history)
        history["iterations"] = np.asarray(history["iterations"], dtype=int)
        history["delta_V0_inf"] = np.asarray(history["delta_V0_inf"], dtype=float)
        history["delta_K_inf"] = np.asarray(history["delta_K_inf"], dtype=float)
        history["V0"] = np.asarray(history["V0"], dtype=float)
        history["K"] = np.asarray(history["K"], dtype=float)
        return history

    def plot_periodic_riccati_trajectories(self, max_cols: int = 4, show: bool = True):
        """
        Plot periodic Riccati iteration history:
        - K trajectories (for all K[i,j] over stage index k) with reduced clutter
        - V0 entries over iteration index
        Requires running the solver with periodic iterative Riccati first.
        """
        history = self.get_periodic_riccati_history()
        if history is None or history["iterations"].size == 0:
            raise RuntimeError("No periodic Riccati history available. Run solve() with periodic_riccati_solver='iterative' first.")

        import matplotlib.pyplot as plt

        its = history["iterations"]
        K_hist = history["K"]  # (n_iter, nu*nx, N)
        V0_hist = history["V0"]  # (n_iter, nx, nx)

        n_iter = its.size
        nK = self.ocp.nu * self.ocp.nx
        stage_idx = np.arange(self.ocp.N)

        def _select_iter_indices(n: int, max_lines: int) -> list[int]:
            if n <= max_lines:
                return list(range(n))
            indices = np.linspace(0, n - 1, max_lines, dtype=int).tolist()
            indices = sorted(set(indices + [0, n - 1]))
            return indices

        ncols_k = min(max_cols, nK)
        nrows_k = int(np.ceil(nK / ncols_k))
        fig_k, axes_k = plt.subplots(nrows_k, ncols_k, figsize=(4.2 * ncols_k, 2.8 * nrows_k), squeeze=False, sharex=True)
        cmap = plt.get_cmap("viridis")
        iter_idx_to_plot = _select_iter_indices(n_iter, max(3, 9))
        for flat_i in range(nK):
            r = flat_i // ncols_k
            c = flat_i % ncols_k
            ax = axes_k[r][c]
            mid_idx = iter_idx_to_plot[len(iter_idx_to_plot) // 2]
            for t in iter_idx_to_plot:
                color = cmap(t / max(n_iter - 1, 1))
                is_first = t == 0
                is_last = t == n_iter - 1
                alpha = 1.0 if (is_first or is_last) else 0.45
                lw = 2.0 if is_last else (1.6 if is_first else 1.0)
                ls = "--" if is_first else "-"
                label = None
                if flat_i == 0:
                    if is_first:
                        label = f"iter {its[t]} (start)"
                    elif is_last:
                        label = f"iter {its[t]} (final)"
                    elif t == mid_idx:
                        label = f"iter {its[t]}"
                ax.plot(stage_idx, K_hist[t, flat_i, :], color=color, alpha=alpha, lw=lw, ls=ls, label=label)
            row = flat_i // self.ocp.nx
            col = flat_i % self.ocp.nx
            ax.set_title(f"K[{row},{col}]")
            ax.grid(True, alpha=0.3)
        if axes_k[0][0].get_visible():
            style_legend(axes_k[0][0].legend(loc="best", fontsize=8, frameon=True))
        for flat_i in range(nK, nrows_k * ncols_k):
            axes_k[flat_i // ncols_k][flat_i % ncols_k].set_visible(False)
        for ax in axes_k[-1, :]:
            if ax.get_visible():
                ax.set_xlabel("stage k")
        fig_k.suptitle("Periodic Riccati: K Trajectories Across Iterations (Selected Passes)")
        fig_k.tight_layout()

        nV = self.ocp.nx * self.ocp.nx
        ncols_v = min(max_cols, nV)
        nrows_v = int(np.ceil(nV / ncols_v))
        fig_v, axes_v = plt.subplots(nrows_v, ncols_v, figsize=(4.2 * ncols_v, 2.8 * nrows_v), squeeze=False, sharex=True)
        outer_hist = self._periodic_riccati_history_outer if self._periodic_riccati_history_outer else [history]
        cmap_outer = plt.get_cmap("plasma")
        for flat_i in range(nV):
            r = flat_i // ncols_v
            c = flat_i % ncols_v
            ax = axes_v[r][c]
            i = flat_i // self.ocp.nx
            j = flat_i % self.ocp.nx
            for h_idx, h in enumerate(outer_hist):
                its_h = np.asarray(h["iterations"])
                V0_h = np.asarray(h["V0"])
                if its_h.size == 0 or V0_h.size == 0:
                    continue
                is_last_outer = h_idx == len(outer_hist) - 1
                color = cmap_outer(h_idx / max(len(outer_hist) - 1, 1))
                alpha = 1.0 if is_last_outer else 0.35
                lw = 1.8 if is_last_outer else 1.0
                label = None
                if flat_i == 0 and (is_last_outer or h_idx == 0):
                    label = f"outer {h['outer_iter']}" if "outer_iter" in h else ("last" if is_last_outer else "first")
                ax.plot(its_h, V0_h[:, i, j], marker="o", ms=2.5, lw=lw, alpha=alpha, color=color, label=label)
            ax.set_title(f"V0[{i},{j}]")
            ax.grid(True, alpha=0.3)
        if axes_v[0][0].get_visible():
            style_legend(axes_v[0][0].legend(loc="best", fontsize=8, frameon=True))
        for flat_i in range(nV, nrows_v * ncols_v):
            axes_v[flat_i // ncols_v][flat_i % ncols_v].set_visible(False)
        for ax in axes_v[-1, :]:
            if ax.get_visible():
                ax.set_xlabel("inner periodic Riccati iteration")
        fig_v.suptitle("Periodic Riccati: V0 Entries (All Outer Iterations)")
        fig_v.tight_layout()

        fig_conv, axes_conv = plt.subplots(1, 2, figsize=(10, 3.5))
        axes_conv[0].semilogy(its, history["delta_V0_inf"], marker="o", ms=3)
        axes_conv[0].set_title(r"$\|\Delta V_0\|_\infty$")
        axes_conv[0].set_xlabel("iteration")
        axes_conv[0].grid(True, alpha=0.3)
        axes_conv[1].semilogy(its, history["delta_K_inf"], marker="o", ms=3)
        axes_conv[1].axhline(history["tol"], color="r", ls="--", lw=1.0, label="tol")
        axes_conv[1].set_title(r"$\|\Delta K\|_\infty$")
        axes_conv[1].set_xlabel("iteration")
        axes_conv[1].grid(True, alpha=0.3)
        style_legend(axes_conv[1].legend())
        fig_conv.suptitle("Periodic Riccati Convergence")
        fig_conv.tight_layout()

        if show:
            plt.show()

        return fig_k, fig_v, fig_conv
    
    def _compute_periodic_feedback_newton(self, Xnom: np.ndarray, Unom: np.ndarray, eta_stages: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj_old: np.ndarray,) -> ca.DM:
        """
        Compute periodic feedback gains by solving the riccati equations with newtons method.
        Equation system to solve:
        V_N = V_0
        K_k = -ca.solve(R_k + B_k.T @ V_(k+1) @ B_k + alpha * I, S_k + B_k.T @ V_(k+1) @ A_k - alpha * bar(K_k))  k = 0, ..., N-1
        V_k = Q_k + A_k.T @ V_(k+1) @ A_k + alpha * bar(K_k).T @ bar(K_k)
              + (S_k.T + A_k.T @ V_(k+1) @ B_k - alpha * bar(K_k).T) @ K_k  k = 0, ..., N-1
        """

        nx = self.ocp.nx
        n_sym = int(nx * (nx + 1) / 2)

        # build linearizations and cost matrices per stage for reuse
        A_lin = ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.x)
        B_lin = ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.u)
        Gamma_lin = ca.jacobian(self.ocp.dyn_discr_expr, self.ocp.w)
        dyn_lin_func = ca.Function(
            "periodic_dyn_lin",
            [self.ocp.x, self.ocp.x_next, self.ocp.u, self.ocp.w, self.ocp.theta, self.ocp.par],
            [A_lin, B_lin, Gamma_lin],
        )

        stage_data = []
        Theta_dm = ca.DM(Theta)
        w_zero = ca.DM(np.zeros(self.ocp.nw))
        for k in range(self.ocp.N):
            xk = ca.DM(Xnom[:, k])
            uk = ca.DM(Unom[:, k])
            par_k = ca.DM(Par_prob[:, k])
            x_next_k = ca.DM(Xnom[:, k + 1])
            A_k, B_k, Gamma_k = dyn_lin_func(xk, x_next_k, uk, w_zero, Theta_dm, par_k)
            C_k = self.C_k_func(xk, uk, ca.DM(eta_stages[:, k]), Theta_dm, par_k)
            stage_data.append({"A": A_k, "B": B_k, "Gamma": Gamma_k, "Q": C_k[:nx, :nx], "S": C_k[nx:, :nx], "R": C_k[nx:, nx:]})

        eta_sym = ca.SX.sym("eta_periodic_V0", n_sym)
        L_sym = self._lower_from_eta(eta_sym, nx)
        V0_sym = L_sym @ L_sym.T
        V_next = V0_sym
        K_seq = [None] * self.ocp.N
        alpha = self.options.riccati_step_regu
        for idx in range(self.ocp.N - 1, -1, -1):
            stage = stage_data[idx]
            V_next_stage = V_next
            K_bar_vec = ca.DM(kfb_vec_traj_old[:, idx])
            K_bar = ca.reshape(K_bar_vec, (self.ocp.nu, self.ocp.nx))
            # Use the same regularized quadratic blocks as self.riccati_step.
            R_tilde = stage["R"] + stage["B"].T @ V_next_stage @ stage["B"] + alpha * ca.SX.eye(self.ocp.nu)
            S_tilde = stage["S"] + stage["B"].T @ V_next_stage @ stage["A"] - alpha * K_bar
            Q_tilde = stage["Q"] + stage["A"].T @ V_next_stage @ stage["A"] + alpha * K_bar.T @ K_bar
            K_k = -ca.solve(R_tilde, S_tilde)
            V_next = Q_tilde + S_tilde.T @ K_k
            K_seq[idx] = K_k
        V0_result = V_next
        residual = symmToVec(V0_result - V0_sym)

        self._newton_fun_counter += 1
        suffix = str(self._newton_fun_counter)
        residual_func = ca.Function("periodic_residual_" + suffix, [eta_sym], [residual])
        jacobian_func = ca.Function("periodic_residual_jac_" + suffix, [eta_sym], [ca.jacobian(residual, eta_sym)])
        V0_from_eta_func = ca.Function("periodic_V0_from_eta_" + suffix, [eta_sym], [V0_sym])

        stage0_C = self.C_k_func(ca.DM(Xnom[:, 0]), ca.DM(Unom[:, 0]), ca.DM(eta_stages[:, 0]), Theta_dm, ca.DM(Par_prob[:, 0]))
        V0_guess = np.array(stage0_C[:nx, :nx].full())
        V0_guess += np.eye(nx) * 1e-8
        eta_vec = self._eta_from_psd_matrix(V0_guess)

        tol = self.options.periodic_riccati_convtol
        max_iter = self.options.periodic_riccati_max_iter
        converged = False
        step_norm = np.inf
        self._periodic_riccati_history = {
            "iterations": [],
            "V0": [],
            "K": [],
            "delta_V0_inf": [],
            "delta_K_inf": [],
            "converged": False,
            "tol": float(tol),
            "max_iter": int(max_iter),
        }

        for j in range(max_iter):
            res_eval = residual_func(ca.DM(eta_vec))
            res = res_eval.full().flatten()
            J = jacobian_func(ca.DM(eta_vec)).full()
            delta = np.linalg.lstsq(J, -res, rcond=None)[0]
            eta_vec = eta_vec + delta.reshape(-1, 1)
            step_norm = np.linalg.norm(delta, ord=np.inf)
            V0_iter = V0_from_eta_func(ca.DM(eta_vec)).full()
            self._periodic_riccati_history["iterations"].append(j + 1)
            self._periodic_riccati_history["V0"].append(np.array(V0_iter, dtype=float, copy=True))
            self._periodic_riccati_history["K"].append(np.zeros((self.ocp.nu * self.ocp.nx, self.ocp.N)))
            self._periodic_riccati_history["delta_V0_inf"].append(float(np.linalg.norm(res, ord=np.inf)))
            self._periodic_riccati_history["delta_K_inf"].append(float(step_norm))
            if step_norm < tol:
                converged = True
                self._periodic_riccati_history["converged"] = True
                print(f"Periodic Riccati Newton did converge after {j + 1} iterations")
                break

        if not converged:
            print(f"Periodic Riccati Newton did not converge after {max_iter} passes (|Δeta|≈{step_norm:.3e})")

        V_terminal = V0_from_eta_func(ca.DM(eta_vec)).full()
        _, K_traj = self._periodic_riccati_pass(V_terminal, Xnom, Unom, eta_stages, Theta, Par_prob, kfb_vec_traj_old, collect_K=True)
        return K_traj

    def _solve_periodic_covariance_adjoint(self, Xnom: np.ndarray, Unom: np.ndarray, eta_stages: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj: np.ndarray,) -> ca.DM:
        """Solve the periodic backward Lyapunov equation for the SIRO adjoint."""
        F: list[np.ndarray] = []
        D: list[np.ndarray] = []
        for k in range(self.ocp.N):
            F.append(np.asarray(self.eval_closed_loop_matrix(Xnom[:, k], Xnom[:, k + 1], Unom[:, k], 0, kfb_vec_traj[:, k], Theta, Par_prob[:, k],).full(), dtype=float,))
            D_k = np.asarray(self.eval_covariance_cost_matrix(Xnom[:, k], Unom[:, k], eta_stages[:, k], kfb_vec_traj[:, k],Theta, Par_prob[:, k],).full(), dtype=float,)
            D.append(0.5 * (D_k + D_k.T))
        lambdas = solve_periodic_adjoint(F, D, residual_tol=max(1e-10, 10.0 * self.options.periodic_covariance_convtol))
        return ca.horzcat(*[symmToVec(Lambda) for Lambda in lambdas])

    def _solve_periodic_covariance(self, Xnom: np.ndarray, Unom: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj: np.ndarray, sigma_vec_traj: np.ndarray, P0_init: np.ndarray,) -> tuple[np.ndarray, ca.DM]:
        if self.options.periodic_covariance_solver == "iterative":
            return self._solve_periodic_covariance_iterative(Xnom, Unom, Theta, Par_prob, kfb_vec_traj, sigma_vec_traj, P0_init)
        if self.options.periodic_covariance_solver == "newton":
            return self._solve_periodic_covariance_newton(Xnom, Unom, Theta, Par_prob, kfb_vec_traj, sigma_vec_traj, P0_init)
        raise ValueError("Periodic covariance solver type not available!")
    
    def _propagate_covariance_trajectory(self, P0: np.ndarray, Xnom: np.ndarray, Unom: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj: np.ndarray, sigma_vec_traj: np.ndarray) -> ca.DM:
        p0_vec = symmToVec(P0)
        return self.eval_dyn_ellipsoid(p0_vec, Xnom[:,:-1], Xnom[:, 1:], Unom, kfb_vec_traj, Theta, Par_prob[:,:-1], sigma_vec_traj)


    def _solve_periodic_covariance_iterative(self, Xnom: np.ndarray, Unom: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj: np.ndarray, sigma_vec_traj: np.ndarray, P0_init: np.ndarray,) -> tuple[np.ndarray, ca.DM]:
        max_iter = self.options.periodic_covariance_max_iter
        tol = self.options.periodic_covariance_convtol
        P0_current = np.array(P0_init, dtype=float, copy=True)
        converged = False

        for j in range(max_iter):
            p_traj = self._propagate_covariance_trajectory(P0_current, Xnom, Unom, Theta, Par_prob, kfb_vec_traj, sigma_vec_traj)
            Pn = vecToSymm(p_traj[:,-1], self.ocp.nx)
            delta = np.linalg.norm(Pn - P0_current, ord=np.inf)
            P0_current = Pn
            if delta < tol:
                print(f"Periodic covariance iteration converged after {j + 1} passes")
                converged = True
                break

        if not converged:
            print(f"Periodic covariance iteration did not converge after {max_iter} passes (|ΔP0|≈{delta:.3e})")

        p_traj = self._propagate_covariance_trajectory(P0_current, Xnom, Unom, Theta, Par_prob, kfb_vec_traj, sigma_vec_traj)
        return P0_current, p_traj

    def _solve_periodic_covariance_newton(self, Xnom: np.ndarray, Unom: np.ndarray, Theta: np.ndarray, Par_prob: np.ndarray, kfb_vec_traj: np.ndarray, sigma_vec_traj: np.ndarray, P0_init: np.ndarray,) -> tuple[np.ndarray, ca.DM]:
        n_sym = int(self.ocp.nx * (self.ocp.nx + 1) / 2)
        max_iter = self.options.periodic_covariance_max_iter
        tol = self.options.periodic_covariance_convtol

        eta_sym = ca.SX.sym("eta_periodic_P0", n_sym)
        L_sym = self._lower_from_eta(eta_sym, self.ocp.nx)
        P0_sym = L_sym @ L_sym.T
        p0_sym = symmToVec(P0_sym)
        p_traj_sym = self.eval_dyn_ellipsoid(p0_sym, Xnom[:,:-1], Xnom[:, 1:], Unom, kfb_vec_traj, Theta, Par_prob[:,:-1], sigma_vec_traj)
        residual_sym = p_traj_sym[:,-1] - p0_sym

        self._newton_fun_counter += 1
        suffix = str(self._newton_fun_counter)
        residual_func = ca.Function("periodic_cov_residual_" + suffix, [eta_sym], [residual_sym])
        jacobian_func = ca.Function("periodic_cov_residual_jac_" + suffix, [eta_sym], [ca.jacobian(residual_sym, eta_sym)])
        P0_from_eta_func = ca.Function("periodic_cov_P0_from_eta_" + suffix, [eta_sym], [P0_sym])

        eta_vec = self._eta_from_psd_matrix(np.array(P0_init, dtype=float, copy=True))
        converged = False

        for _ in range(max_iter):
            res = residual_func(ca.DM(eta_vec)).full().flatten()
            jac = jacobian_func(ca.DM(eta_vec)).full()
            delta = np.linalg.lstsq(jac, -res, rcond=None)[0].reshape(-1, 1)
            eta_vec = eta_vec + delta
            step_norm = np.linalg.norm(delta, ord=np.inf)
            if step_norm < tol:
                converged = True
                break

        if not converged:
            print(f"Periodic covariance Newton did not converge after {max_iter} passes (|Δeta|≈{step_norm:.3e})")

        P0_current = P0_from_eta_func(ca.DM(eta_vec)).full()
        p_traj = self._propagate_covariance_trajectory(P0_current, Xnom, Unom, Theta, Par_prob, kfb_vec_traj, sigma_vec_traj)
        return P0_current, p_traj

    def _lower_from_eta(self, eta: ca.SX, n: int) -> ca.SX:
        L = ca.SX.zeros(n, n)
        idx = 0
        for col in range(n):
            for row in range(col, n):
                L[row, col] = eta[idx]
                idx += 1
        return L

    def _eta_from_psd_matrix(self, M: np.ndarray) -> np.ndarray:
        M_sym = 0.5 * (M + M.T)
        n = M_sym.shape[0]
        jitter = 1e-12
        I = np.eye(n)
        for _ in range(12):
            try:
                L = np.linalg.cholesky(M_sym + jitter * I)
                return self._eta_from_lower_matrix(L)
            except np.linalg.LinAlgError:
                jitter *= 10.0
        raise np.linalg.LinAlgError("Could not compute Cholesky factor for Newton initialization.")

    def _eta_from_lower_matrix(self, L: np.ndarray) -> np.ndarray:
        eta = []
        n = L.shape[0]
        for col in range(n):
            for row in range(col, n):
                eta.append(L[row, col])
        return np.array(eta, dtype=float).reshape(-1, 1)

    def Pvec_traj_to_P_list(self, Pvec: np.ndarray) -> list[np.ndarray]:
        """
        Convert trajectory of Pvec (int(nx*(nx+1)/2), N+1) to list of P matrices [P0, P1, ..., PN] with each Pi of shape (nx, nx).
        """
        P_list = [vecToSymm(Pvec[:,k], self.ocp.nx) for k in range(Pvec.shape[1])]
        return P_list

    def _sigma_mats_to_vec_traj(self, Theta: np.ndarray) -> np.ndarray:
        return np.array(self.eval_sigma_vec_traj(ca.DM(Theta)).full(), dtype=float)
    
    def Kvec_traj_to_K_list(self, Kvec: np.ndarray) -> list[np.ndarray]:
        """
        Convert trajectory of Kvec (nu*nx, N) to list of K matrices [K0, K1, ..., K(N-1)] with each Ki of shape (nu, nx).
        """
        K_list = [np.reshape(Kvec[:,k], (self.ocp.nu, self.ocp.nx), order="F") for k in range(Kvec.shape[1])]
        return K_list

    def K_list_to_Kvec_traj(self, K_list: list[np.ndarray]) -> ca.DM:
        """
        Convert list of K matrices [K0, K1, ..., K(N-1)] with each Ki of shape (nu, nx) to trajectory of Kvec (nu*nx, N).
        """
        Kvec = ca.DM([K_list[k].flatten(order="F") for k in range(len(K_list))]).T
        return Kvec

    def mu_to_eta(self, mu: np.ndarray, backoff: np.ndarray, backoff_factor) -> np.ndarray:
        return 0.5 * mu * backoff_factor**2/ backoff

    def solver_info_str(self) -> str:
        solver_str = ""
        if self.options.compute_riccati:
            solver_str += "Riccati-"

        solver_str += "ZORO"
        if self.options.compute_riccati:
            if self.options.riccati_only_use_const_cost:
                solver_str += " (constant cost)"
            if self.options.riccati_constraint_cost == RiccatiConstraintCost.HESSIAN_LOG:
                solver_str += " (log-barrier hessian)"
        if self.options.compute_riccati and self.options.riccati_constraint_cost == RiccatiConstraintCost.LAGRANGE_MULTIPLIERS:
            solver_str = "SIRO"
        if self.options.gradient_correction:
            solver_str += " with gradient correction"
        return solver_str
    
    def get_std_list(self, a, a_tilde, P, K, **unused):
        std_list = np.zeros(self.ocp.N + 1)
        for k in range(self.ocp.N):
            std_list[k] = ca.sqrt(self.energy_norm_squared(a + ca.reshape(K[k], self.ocp.nu, self.ocp.nx).T @ a_tilde, ca.reshape(P[k], self.ocp.nx, self.ocp.nx)))
        std_list[self.ocp.N] = ca.sqrt(self.energy_norm_squared(a, ca.reshape(P[self.ocp.N], self.ocp.nx, self.ocp.nx)))
        return std_list

    def energy_norm_squared(self, x, A):
        return x.T @ A @ x
