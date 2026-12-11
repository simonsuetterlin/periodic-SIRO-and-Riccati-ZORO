from dataclasses import dataclass

import casadi as ca
import numpy as np

from src.ocp_description import OcpDescription
from src.utils import CovariancePropagation, integrate_RK4

rad_per_deg = np.pi / 180 # conversion factor from degrees to radians

@dataclass
class KiteParams:
    N: int # discrete time steps
    dt: float # time step duration (s)
    E0: float # glide ratio in absence of steering deflection (non-dimensional)
    v0: float # apparent windspeed (m/s)
    ctilde: float # coefficient for glide ratio in dependence of steering angle (non-dimensional)
    rho: float # air density (kg / m^3)
    L: float # tether length (m)
    A: float # kite area (m^2)
    beta: float # related to angle between wind and boat (rad)
    hmin: float # minimal height (m)
    hmax: float # maximal height (m)
    umin: float # lower control constraint (non-dimensional)
    umax: float # upper control constraint (non-dimensional)
    x0: np.ndarray # initial state [phi, theta, psi] in rad
    std_procnoise: np.ndarray # process noise standard deviations in state order
    std_wind: float
    fixed_initial_state_periodic_idx: np.ndarray | None
    riccati_step_regu: float
    nominal_step_regu: float

    violation_probability: float # chance that a constraint gets violated
    backoff_eps: float
    linear_solver: str # type of linear solver
    model: str # which model to use
    periodic: bool # if problem should be periodic

    periodic_riccati_solver: str
    periodic_covariance_solver: str
    covariance_propagation: CovariancePropagation = "covariance"
    qr_regularization: float = 1e-16
    feedback_regularization: float = 0.0
    nominal_initialization: bool = False

    @property
    def T(self) -> float:
        return self.N * self.dt  # continuous time horizon (s)

    def glide_ratio(self, u):
        return self.E0 - self.ctilde * u**2  # glide ratio without steering deflection

    def height(self, theta, phi):
        return self.L * ca.sin(theta) * ca.cos(phi)

    def thrust_force(self, theta, phi, u):
        PD = self.rho * self.v0 ** 2 / 2
        E = self.glide_ratio(u)
        TF = (PD * self.A * ca.cos(theta)**2 * (E + 1) * ca.sqrt(E**2 + 1) * ( ca.cos(theta) * np.cos(self.beta) + ca.sin(theta) * np.sin(self.beta) * ca.sin(phi)))
        return TF   

def setup_kite_model(params: KiteParams, periodic: bool | None = None) -> OcpDescription:
    if periodic is None:
        periodic = params.periodic

    # states
    phi = ca.SX.sym("phi")      # azimuth angle (rad)
    theta_state = ca.SX.sym("theta")  # zenith angle (rad)
    psi = ca.SX.sym("psi")      # heading angle (rad)
    x = ca.vertcat(phi, theta_state, psi)
    x_next = ca.SX.sym("x_next", x.shape)

    # controls
    u = ca.SX.sym("u")  # steering deflection (non-dimensional)

    par = ca.SX.sym("par")
    t = ca.SX.sym("t")

    if periodic:
        dt = ca.SX.sym("dt")
        theta = dt
    else:
        dt = params.dt
        theta = ca.SX.sym("theta", 0)

    # noise
    w_proc = ca.SX.sym("w_proc", x.shape[0])  # process noise
    w_wind = ca.SX.sym("w_wind") # unknown wind speed
    w = ca.veccat(w_proc, w_wind) # all uncertainty

    sigma_mats = []
    for k in range(params.N + 1):
        sigma_mats.append(np.eye(w.shape[0]))

    # dynamics
    L = params.L
    E = params.glide_ratio(u)
    va = (params.v0 + params.std_wind * w_wind) * E * ca.cos(theta_state)

    theta_dot = va /  L * (ca.cos(psi) - ca.tan(theta_state) / E )
    phi_dot = - va * ca.sin(psi) / ( L * ca.sin(theta_state))
    psi_dot = va / params.L * u + phi_dot * ca.cos(theta_state)

    xdot = ca.vertcat(phi_dot, theta_dot, psi_dot)
    xdot += params.std_procnoise * w_proc  # add process noise

    f_discrete = integrate_RK4(xdot_expr=xdot, dt=dt, x_expr=x, u_expr=u, w_expr=w, theta_expr=par, t = t)

    # cost
    cost_stage = -params.thrust_force(theta_state, phi, u) / params.N
    cost_terminal = ca.SX(0)  # no terminal cost

    # constraints
    constr_hmin = params.hmin - params.height(theta_state, phi)  # minimal height constraint
    constr_hmax = params.height(theta_state, phi) - params.hmax
    constr_umin = -u + params.umin  # lower control constraint
    constr_umax = u - params.umax  # upper control constraint
    constr_phimin = phi - np.pi/2
    constr_phimax = -np.pi/2 - phi

    if periodic:
        constr_theta = ca.vertcat()
        theta_lb = np.array([0.3], dtype=float)
        theta_ub = np.array([0.3], dtype=float)
    else:
        constr_theta = ca.vertcat()
        theta_lb = np.array([], dtype=float)
        theta_ub = np.array([], dtype=float)
    
    constr_stage = ca.vertcat(constr_hmin, constr_umin, constr_umax, constr_phimin, constr_phimax, constr_hmax)
    constr_terminal = ca.vertcat() if periodic else ca.vertcat(constr_hmin, constr_hmax)

    Q_ricc_k = np.eye(x.shape[0])
    R_ricc_k = 1e-2 * np.eye(u.shape[0])
    Q_ricc_N = np.eye(x.shape[0])

    weight_constr_stage =  np.ones((constr_stage.shape[0],))
    weight_constr_stage[0] = 10
    weight_constr_stage[-1] = 10
    weight_constr_terminal = 1 * np.ones((constr_terminal.shape[0],))

    ocp = OcpDescription(
        x = x,
        x_next = x_next,
        u = u,
        w = w,
        sigma_mats=sigma_mats,
        t = t,
        T = params.T,
        N = params.N,
        theta=theta,
        constr_theta_expr=constr_theta,
        theta_lb=theta_lb,
        theta_ub=theta_ub,
        dyn_discr_expr = f_discrete,
        cost_stage_expr = cost_stage,
        cost_terminal_expr = cost_terminal,
        constr_stage_expr = constr_stage,
        constr_terminal_expr = constr_terminal,
        cost_uncertainty_Q_stage = Q_ricc_k,
        cost_uncertainty_R = R_ricc_k,
        cost_uncertainty_Q_terminal = Q_ricc_N,
        weight_constr_unc_stage = weight_constr_stage,
        weight_constr_unc_terminal = weight_constr_terminal,
        fixed_initial_state_for_periodic = False,
        fixed_initial_state_idx_for_periodic = params.fixed_initial_state_periodic_idx,
    )

    return ocp
