from dataclasses import dataclass, field

import casadi as ca
import numpy as np


@dataclass
class OcpDescription:
    x: ca.SX  # state symbol
    x_next: ca.SX  # x_k+1 symbol
    u: ca.SX  # control symbol
    t: ca.SX # time symbol
    T: float # time horizon
    N: int  # OCP horizon
    w: ca.SX = ca.SX()  # disturbance symbol
    sigma_mats: list = field(default_factory=list) # covariance matrices for w, possibly symbolic in theta
    theta: ca.SX = ca.SX()  # decision parameter symbol
    par: ca.SX = ca.SX()  # parameter symbol
    par_values: np.ndarray = field(default_factory=lambda: np.array([])) # actual parameter values
    slack_stage: ca.SX = ca.SX()  # slack variable
    slack_terminal: ca.SX = ca.SX()  # slack variable
    dyn_discr_expr: ca.SX = ca.SX(0)  # dynamics expression
    cost_stage_expr: ca.SX = ca.SX(0)  # scalar stage cost expression
    cost_terminal_expr: ca.SX = ca.SX(0)  # scalar terminal cost expression
    constr_stage_expr: ca.SX = ca.SX()  # stage constraint expression
    constr_terminal_expr: ca.SX = ca.SX()  # terminal constraint expression
    constr_theta_expr: ca.SX = ca.SX() # parameter constraint expression
    theta_lb: np.ndarray = field(default_factory=lambda: np.array([]))
    theta_ub: np.ndarray = field(default_factory=lambda: np.array([]))
    fixed_initial_state_for_periodic: bool = False # determines of the initial state should be fixed for periodic problems
    fixed_initial_state_idx_for_periodic: np.ndarray | None = None  # optional indices of x0 to fix for periodic problems

    # for SIRO and Riccai-ZORO
    state_feedback_gain: np.ndarray = field(default_factory=lambda: np.array([]))
    cost_uncertainty_Q_stage: np.ndarray = field(default_factory=lambda: np.array([]))
    cost_uncertainty_R: np.ndarray = field(default_factory=lambda: np.array([]))
    cost_uncertainty_S: np.ndarray = field(default_factory=lambda: np.array([]))
    cost_uncertainty_Q_terminal: np.ndarray = field(default_factory=lambda: np.array([]))
    backoff_eps: float = 1e-4
    weight_constr_unc_stage: np.ndarray = field(default_factory=lambda: np.array([]))
    weight_constr_unc_terminal: np.ndarray = field(default_factory=lambda: np.array([]))
    weight_loss_unc_stage: np.ndarray = field(default_factory=lambda: np.array([]))
    weight_loss_unc_terminal: np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self):
        if self.state_feedback_gain.size == 0:
            self.state_feedback_gain = np.zeros((self.nu, self.nx))
        if self.cost_uncertainty_Q_stage.shape[0] == 0:
            self.cost_uncertainty_Q_stage = np.zeros((self.nx, self.nx))
        if self.cost_uncertainty_R.shape[0] == 0:
            self.cost_uncertainty_R = 1e-6 * np.eye(self.nu)
        if self.cost_uncertainty_S.shape[0] == 0:
            self.cost_uncertainty_S = np.zeros((self.nu, self.nx))
        if self.cost_uncertainty_Q_terminal.shape[0] == 0:
            self.cost_uncertainty_Q_terminal = np.zeros((self.nx, self.nx))
        if self.weight_constr_unc_stage.size == 0:
            self.weight_constr_unc_stage = np.ones((self.n_stage_constr,))
        if self.weight_constr_unc_terminal.size == 0:
            self.weight_constr_unc_terminal = np.ones((self.n_terminal_constr,))
        if self.theta_lb.size == 0:
            self.theta_lb = -np.inf * np.ones((self.ntheta,))
        if self.theta_ub.size == 0:
            self.theta_ub = np.inf * np.ones((self.ntheta,))

    @property
    def nx(self) -> int:
        return self.x.shape[0]
    
    @property
    def nu(self) -> int:
        return self.u.shape[0]

    @property
    def ntheta(self) -> int:
        return self.theta.shape[0]
    
    @property
    def npar(self) -> int:
        return self.par.shape[0]

    @property
    def nw(self) -> int:
        return self.w.shape[0]
    
    @property
    def dt(self) -> float:
        return self.T / self.N
    
    @property
    def n_stage_constr(self) -> int:
        return self.constr_stage_expr.shape[0]

    @property
    def n_terminal_constr(self) -> int:
        return self.constr_terminal_expr.shape[0]
    
    @property
    def n_slack_stage(self) -> int:
        return self.slack_stage.shape[0]

    @property
    def n_slack_terminal(self) -> int:
        return self.slack_terminal.shape[0]

    @property
    def n_dist(self) -> int:           # number of disturbance values
        return self.w.shape
    
    @property
    def stage_constr_lb(self) -> np.ndarray:
        return -np.inf * np.ones((self.n_stage_constr,))
    
    @property
    def stage_constr_ub(self) -> np.ndarray:
        return np.zeros((self.n_stage_constr,))
    
    @property
    def terminal_constr_lb(self) -> np.ndarray:
        return -np.inf * np.ones((self.n_terminal_constr,))
    
    @property
    def terminal_constr_ub(self) -> np.ndarray:
        return np.zeros((self.n_terminal_constr,))

    def sigma_mat(self, k: int, theta_value=None):
        sigma_k = self.sigma_mats[k]
        if theta_value is None or self.ntheta == 0:
            return sigma_k
        sigma_eval = ca.substitute(sigma_k, self.theta, theta_value)
        if isinstance(theta_value, (np.ndarray, list, tuple, float, int, ca.DM)):
            return ca.DM(sigma_eval)
        return sigma_eval

    def sigma_vec_traj(self, theta_value=None):
        return ca.horzcat(*[
            ca.reshape(self.sigma_mat(k, theta_value), self.nw * self.nw, 1)
            for k in range(self.N)
        ],)
