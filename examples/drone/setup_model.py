from dataclasses import dataclass, field
from typing import Literal

import casadi as ca
import numpy as np

from src.ocp_description import OcpDescription
from src.utils import CovariancePropagation, integrate_RK4

RK4_SUBSTEPS = 4


@dataclass
class DroneParams:
    dt: float = 0.05
    N: int = 40

    mass: float = 0.5
    inertia: float = 0.04
    arm_length: float = 0.2
    gravity: float = 9.81

    max_fl: float = 8.0
    max_fr: float = 8.0

    x0: np.ndarray = field(default_factory=lambda: np.zeros(6))
    goal: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0], dtype=float))
    reference_type: Literal["point", "circle", "infinity", "hover"] = "point"
    reference_center: tuple[float, float] = (1.0, 1.0)
    reference_radius: float = 0.25
    # Signed width d [m] between the reference bounding box and each
    # corresponding flight-area limit.
    flight_area_distance: float | None = 0.25
    fixed_initial_state_periodic_idx: np.ndarray | None = None
    # Nominal trajectory-tracking cost weights.
    state_tracking_weight: np.ndarray = field(
        default_factory=lambda: np.diag([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    )
    terminal_tracking_weight: np.ndarray = field(
        default_factory=lambda: np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    )
    control_tracking_weight: np.ndarray = field(
        default_factory=lambda: np.diag([0.001, 0.001])
    )

    # Constant uncertainty-cost weights used by the Riccati recursion.
    Q: np.ndarray = field(
        default_factory=lambda: np.diag([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    )
    Q_terminal: np.ndarray = field(
        default_factory=lambda: np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    )
    R: np.ndarray = field(default_factory=lambda: np.diag([0.001, 0.001]))

    pz_min: float = -0.05
    pz_max: float = 2.0
    pitch_max: float = np.pi / 4

    std_w: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.15, 0.15, 0.0, 0.05])
    )
    violation_probability: float = 0.1
    backoff_eps: float = 1e-4

    linear_solver: str = "mumps"
    model: str = "nominal"
    periodic: bool = False
    periodic_riccati_solver: str = "iterative"
    periodic_covariance_solver: str = "iterative"
    riccati_step_regu: float = 0.0
    nominal_step_regu: float = 0.0
    covariance_propagation: CovariancePropagation = "covariance"
    qr_regularization: float = 1e-16
    feedback_regularization: float = 0.0
    periodic_lqr_initialization: bool = False

    @property
    def T(self) -> float:
        return self.N * self.dt

    @property
    def u_equilibrium(self) -> np.ndarray:
        return 0.5 * self.mass * self.gravity * np.ones(2)

    @property
    def x_goal(self) -> np.ndarray:
        return np.concatenate((np.asarray(self.goal, dtype=float), np.zeros(4)))

    @property
    def reference_angular_velocity(self) -> float:
        return 2 * np.pi / self.T

    def reference_trajectory(self) -> np.ndarray:
        if self.reference_type == "point":
            return np.tile(self.x_goal.reshape(-1, 1), (1, self.N + 1))

        if self.reference_type == "hover":
            center = np.asarray(self.reference_center, dtype=float)
            x_ref = np.zeros((6, self.N + 1))
            x_ref[0, :] = center[0]
            x_ref[1, :] = center[1]
            return x_ref

        if self.reference_type == "infinity":
            time_grid = np.arange(self.N + 1, dtype=float) * self.dt
            omega = self.reference_angular_velocity
            angle = omega * time_grid
            radius = self.reference_radius
            center = np.asarray(self.reference_center, dtype=float)

            ax_ref = -radius * omega**2 * np.sin(angle)
            az_ref = -2 * radius * omega**2 * np.sin(2 * angle)
            pitch_ref = np.arctan2(-ax_ref, az_ref + self.gravity)
            dax_dt = -radius * omega**3 * np.cos(angle)
            daz_dt = -4 * radius * omega**3 * np.cos(2 * angle)
            pitch_rate_ref = (
                (az_ref + self.gravity) * (-dax_dt) - (-ax_ref) * daz_dt
            ) / (ax_ref**2 + (az_ref + self.gravity) ** 2)

            x_ref = np.zeros((6, self.N + 1))
            x_ref[0, :] = center[0] + radius * np.sin(angle)
            x_ref[1, :] = center[1] + 0.5 * radius * np.sin(2 * angle)
            x_ref[2, :] = radius * omega * np.cos(angle)
            x_ref[3, :] = radius * omega * np.cos(2 * angle)
            x_ref[4, :] = pitch_ref
            x_ref[5, :] = pitch_rate_ref
            return x_ref

        if self.reference_type != "circle":
            raise ValueError(f"Unsupported drone reference type: {self.reference_type}")

        time_grid = np.arange(self.N + 1, dtype=float) * self.dt
        omega = self.reference_angular_velocity
        angle = omega * time_grid
        radius = self.reference_radius
        center = np.asarray(self.reference_center, dtype=float)

        ax_ref = -radius * omega**2 * np.cos(angle)
        az_ref = -radius * omega**2 * np.sin(angle)
        pitch_ref = np.arctan2(-ax_ref, az_ref + self.gravity)

        x_ref = np.zeros((6, self.N + 1))
        x_ref[0, :] = center[0] + radius * np.cos(angle)
        x_ref[1, :] = center[1] + radius * np.sin(angle)
        x_ref[2, :] = -radius * omega * np.sin(angle)
        x_ref[3, :] = radius * omega * np.cos(angle)
        x_ref[4, :] = pitch_ref
        x_ref[5, :] = np.gradient(pitch_ref, self.dt, edge_order=2)
        return x_ref

    def flight_area_bounds(self) -> tuple[float, float, float, float]:
        """Return box limits for the signed flight-area-limit width ``d`` in m.

        ``d`` is the width between the reference trajectory's bounding box and
        each corresponding limit. Positive widths expand the box and negative
        widths contract it.
        """
        if self.flight_area_distance is None:
            raise ValueError(
                "flight_area_distance must be set to compute flight-area bounds."
            )
        if self.reference_type not in {"circle", "infinity"}:
            raise ValueError(
                "Flight-area bounds are only defined for periodic reference trajectories."
            )

        reference_positions = self.reference_trajectory()[:2, :]
        width = self.flight_area_distance
        return (
            float(np.min(reference_positions[0, :]) - width),
            float(np.max(reference_positions[0, :]) + width),
            float(np.min(reference_positions[1, :]) - width),
            float(np.max(reference_positions[1, :]) + width),
        )


def _reference_expr(params: DroneParams, t: ca.SX) -> ca.SX:
    if params.reference_type == "infinity":
        omega = params.reference_angular_velocity
        angle = omega * t
        radius = params.reference_radius
        center_x, center_z = params.reference_center

        ax_ref = -radius * omega**2 * ca.sin(angle)
        az_ref = -2 * radius * omega**2 * ca.sin(2 * angle)
        pitch_ref = ca.atan2(-ax_ref, az_ref + params.gravity)

        # This derivative follows from differentiating atan2(-ax, az + g).
        dax_dt = -radius * omega**3 * ca.cos(angle)
        daz_dt = -4 * radius * omega**3 * ca.cos(2 * angle)
        pitch_rate_ref = (
            (az_ref + params.gravity) * (-dax_dt) - (-ax_ref) * daz_dt
        ) / (ax_ref**2 + (az_ref + params.gravity) ** 2)

        return ca.vertcat(
            center_x + radius * ca.sin(angle),
            center_z + 0.5 * radius * ca.sin(2 * angle),
            radius * omega * ca.cos(angle),
            radius * omega * ca.cos(2 * angle),
            pitch_ref,
            pitch_rate_ref,
        )

    if params.reference_type == "circle":
        omega = params.reference_angular_velocity
        angle = omega * t
        radius = params.reference_radius
        center_x, center_z = params.reference_center

        ax_ref = -radius * omega**2 * ca.cos(angle)
        az_ref = -radius * omega**2 * ca.sin(angle)
        pitch_ref = ca.atan2(-ax_ref, az_ref + params.gravity)

        # This derivative follows from differentiating atan2(-ax, az + g).
        dax_dt = radius * omega**3 * ca.sin(angle)
        daz_dt = -radius * omega**3 * ca.cos(angle)
        pitch_rate_ref = (
            (az_ref + params.gravity) * (-dax_dt) - (-ax_ref) * daz_dt
        ) / (ax_ref**2 + (az_ref + params.gravity) ** 2)

        return ca.vertcat(
            center_x + radius * ca.cos(angle),
            center_z + radius * ca.sin(angle),
            -radius * omega * ca.sin(angle),
            radius * omega * ca.cos(angle),
            pitch_ref,
            pitch_rate_ref,
        )

    if params.reference_type == "hover":
        center_x, center_z = params.reference_center
        return ca.vertcat(center_x, center_z, 0, 0, 0, 0)

    return ca.DM(params.x_goal)


def setup_drone_ocp(params: DroneParams) -> OcpDescription:
    px = ca.SX.sym("px")
    pz = ca.SX.sym("pz")
    vx = ca.SX.sym("vx")
    vz = ca.SX.sym("vz")
    pitch = ca.SX.sym("pitch")
    pitch_rate = ca.SX.sym("pitch_rate")
    x = ca.vertcat(px, pz, vx, vz, pitch, pitch_rate)
    x_next = ca.SX.sym("x_next", x.shape)

    fl = ca.SX.sym("fl")
    fr = ca.SX.sym("fr")
    u = ca.vertcat(fl, fr)

    w = ca.SX.sym("w", x.shape[0])
    theta = ca.SX.sym("theta", 0)
    t = ca.SX.sym("t")
    par = ca.veccat(t)

    total_thrust = fl + fr
    xdot = ca.vertcat(
        vx,
        vz,
        -total_thrust * ca.sin(pitch) / params.mass,
        -params.gravity + total_thrust * ca.cos(pitch) / params.mass,
        pitch_rate,
        (fr - fl) * params.arm_length / params.inertia,
    )
    xdot += ca.DM(params.std_w) * w

    f_discrete = integrate_RK4(
        x_expr=x,
        u_expr=u,
        w_expr=w,
        theta_expr=theta,
        t=t,
        xdot_expr=xdot,
        dt=params.dt,
        n_steps=RK4_SUBSTEPS,
    )

    x_ref = _reference_expr(params, t)
    x_ref_terminal = ca.DM(params.reference_trajectory()[:, -1])
    u_equilibrium = ca.DM(params.u_equilibrium)
    state_tracking_weight = ca.DM(params.state_tracking_weight)
    terminal_tracking_weight = ca.DM(params.terminal_tracking_weight)
    control_tracking_weight = ca.DM(params.control_tracking_weight)

    cost_stage = (x - x_ref).T @ state_tracking_weight @ (x - x_ref) + (
        u - u_equilibrium
    ).T @ control_tracking_weight @ (u - u_equilibrium)
    if params.periodic:
        # x_N == x_0, so an additional terminal penalty would count that
        # point twice and bias an otherwise cyclic objective.
        cost_terminal = ca.SX(0)
    else:
        cost_terminal = (
            (x - x_ref_terminal).T @ terminal_tracking_weight @ (x - x_ref_terminal)
        )
    constr_umin = -u
    constr_umax = u - ca.DM([params.max_fl, params.max_fr])
    constr_pz_min = params.pz_min - pz
    constr_pz_max = pz - params.pz_max
    constr_pitch_max = pitch - params.pitch_max
    constr_pitch_min = -pitch - params.pitch_max
    constr_stage_terms = [
        constr_umin,
        constr_umax,
        constr_pitch_max,
        constr_pitch_min,
    ]
    constr_terminal_terms = [constr_pitch_max, constr_pitch_min]

    if not params.periodic:
        constr_stage_terms.extend((constr_pz_min, constr_pz_max))
        constr_terminal_terms.extend((constr_pz_min, constr_pz_max))

    if (
        params.reference_type in {"circle", "infinity"}
        and params.flight_area_distance is not None
    ):
        left, right, lower, upper = params.flight_area_bounds()
        constr_left = left - px
        constr_right = px - right
        constr_lower = lower - pz
        constr_upper = pz - upper
        constr_stage_terms.extend(
            (constr_left, constr_right, constr_lower, constr_upper)
        )
        constr_terminal_terms.extend(
            (
                constr_left,
                constr_right,
                constr_lower,
                constr_upper,
            )
        )

    constr_stage = ca.vertcat(*constr_stage_terms)
    constr_terminal = (
        ca.vertcat() if params.periodic else ca.vertcat(*constr_terminal_terms)
    )

    sigma_mats = [np.eye(w.shape[0]) for _ in range(params.N + 1)]
    par_values = (np.arange(params.N + 1, dtype=float) * params.dt).reshape(1, -1)

    ocp = OcpDescription(
        x=x,
        x_next=x_next,
        u=u,
        t=t,
        T=params.T,
        N=params.N,
        w=w,
        sigma_mats=sigma_mats,
        theta=theta,
        par=par,
        par_values=par_values,
        dyn_discr_expr=f_discrete,
        cost_stage_expr=cost_stage,
        cost_terminal_expr=cost_terminal,
        constr_stage_expr=constr_stage,
        constr_terminal_expr=constr_terminal,
        cost_uncertainty_Q_stage=params.Q,
        cost_uncertainty_R=params.R,
        cost_uncertainty_Q_terminal=params.Q_terminal,
        fixed_initial_state_for_periodic=False,
        fixed_initial_state_idx_for_periodic=params.fixed_initial_state_periodic_idx,
    )
    return ocp
