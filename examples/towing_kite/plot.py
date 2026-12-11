from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.towing_kite.setup_model import KiteParams, rad_per_deg
from src.visualizations_general import (
    ANNOTATION_BOX_STYLE,
    FONT_SIZES,
    FRAME_EDGE_COLOR,
    STYLE_NAME,
    _compose_title,
    _covariance_from_flat_vector,
    _maybe_show,
    _set_default_filename,
    _to_numpy_array,
    latexify_plots,
    thesis_plot_style,
)

TITLE_Y_OFFSET = 0.07

def _ellipsoid_surface_2D(P: np.ndarray, n: int = 100):
    phi = np.linspace(0, 2 * np.pi, n)
    c = np.vstack([np.cos(phi), np.sin(phi)])  # points on unit circle / vectors of all directions

    v = np.zeros((2, n))
    for i in range(n):
        dir = c[:, i]
        # support function argmax in direction [c:,i]
        v[:, i] = (P @ dir) / np.sqrt(dir.T @ P @ dir + 1e-8)
    return v

def _style_axis_ticks(ax) -> None:
    ax.tick_params(
        axis="both",
        which="major",
        color=FRAME_EDGE_COLOR,
        length=4.0,
        width=0.9,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        color=FRAME_EDGE_COLOR,
        length=2.5,
        width=0.7,
    )


def _kite_covariance_sequence(P, horizon: int, state_dim: int) -> list[np.ndarray]:
    if P is None:
        raise ValueError("Covariance sequence P must not be None when plotting ellipsoids.")

    covariances: list[np.ndarray] = []

    def _append_cov(matrix_like) -> None:
        matrix = _to_numpy_array(matrix_like)
        if matrix.shape == (state_dim, state_dim):
            covariances.append(0.5 * (matrix + matrix.T))
            return
        covariances.append(_covariance_from_flat_vector(matrix, state_dim))

    if isinstance(P, (list, tuple)):
        for entry in P:
            _append_cov(entry)
    else:
        P_arr = _to_numpy_array(P)
        lower_len = state_dim * (state_dim + 1) // 2
        square_len = state_dim * state_dim

        if P_arr.ndim == 3:
            if P_arr.shape[0] == state_dim and P_arr.shape[1] == state_dim:
                for k in range(min(P_arr.shape[2], horizon)):
                    covariances.append(0.5 * (P_arr[:, :, k] + P_arr[:, :, k].T))
            elif P_arr.shape[1] == state_dim and P_arr.shape[2] == state_dim:
                for k in range(min(P_arr.shape[0], horizon)):
                    covariances.append(0.5 * (P_arr[k] + P_arr[k].T))
            else:
                raise ValueError(
                    f"Unsupported covariance tensor shape {P_arr.shape}; expected (state_dim, state_dim, horizon)."
                )
        elif P_arr.ndim == 2:
            if P_arr.shape[0] in (lower_len, square_len):
                for k in range(min(P_arr.shape[1], horizon)):
                    covariances.append(_covariance_from_flat_vector(P_arr[:, k], state_dim))
            elif P_arr.shape[1] in (lower_len, square_len):
                for k in range(min(P_arr.shape[0], horizon)):
                    covariances.append(_covariance_from_flat_vector(P_arr[k, :], state_dim))
            else:
                raise ValueError(
                    f"Unsupported covariance matrix shape {P_arr.shape}; expected either (lower_tri, horizon) or (horizon, lower_tri) formats."
                )
        else:
            _append_cov(P_arr)

    if not covariances:
        raise ValueError("Covariance sequence is empty.")

    if len(covariances) < horizon:
        covariances.extend([covariances[-1]] * (horizon - len(covariances)))
    return covariances[:horizon]


def _title_margin(fig: plt.Figure, title_font_size: float, has_param_text: bool) -> float:
    fig_height = max(fig.get_figheight(), 1e-6)
    points_to_fig = 1.0 / (72.0 * fig_height)
    title_height = title_font_size * points_to_fig
    param_height = 0.0
    gap = 0.004

    margin = title_height + gap
    if has_param_text:
        margin += param_height + gap
    return min(max(margin, 0.05), 0.18)


def draw_kite_results(
    ax: plt.Axes,
    params: KiteParams,
    X: np.ndarray,
    U: np.ndarray,
    P: list[np.ndarray] | None = None,
    *,
    panel_title: str | None = None,
    xaxis_label: bool = True,
    yaxis_label: bool = True,
    mark_initial_state: bool = True,
    title_font_size: float = 12.0,
    label_font_size: float = 10.0,
    annotation_font_size: float = 10.0,
) -> tuple[str, str]:
    """Draw a towing-kite trajectory on an existing axis without figure side effects.

    X[0, :] contains the time series of phi (in rad)
    X[1, :] contains the time series of theta (in rad)
    P = list of uncertainty ellipsoids
    """
    L = params.L
    N = X.shape[1] - 1
    phi = X[0, :]
    theta = X[1, :]

    show_uncertainty = params.model != "nominal" and P is not None

    if show_uncertainty:
        covariances = _kite_covariance_sequence(P, horizon=N + 1, state_dim=X.shape[0])
        P_surf = [
            X[:2, k][:, None] / rad_per_deg + _ellipsoid_surface_2D(cov[:2, :2]) / rad_per_deg
            for k, cov in enumerate(covariances)
        ]

    TF = [
        float(params.thrust_force(theta=theta[k], phi=phi[k], u=float(U[0, k]))) / 1000
        for k in range(N)
    ]
    TFavg = np.mean(TF)

    phi_constr = np.linspace(-1, 1, 100) * 70 * rad_per_deg
    for height, label in ((params.hmin, "Constraints"), (params.hmax, None)):
        sine_theta = height / L / np.cos(phi_constr)
        valid = np.abs(sine_theta) <= 1
        theta_constr = np.full_like(phi_constr, np.nan)
        theta_constr[valid] = np.arcsin(sine_theta[valid])
        ax.plot(
            phi_constr / rad_per_deg,
            theta_constr / rad_per_deg,
            "-", color="C2", label=label,
        )

    if mark_initial_state:
        ax.plot(phi[0] / rad_per_deg, theta[0] / rad_per_deg, "x", color="C0", label="initial state")
    if show_uncertainty:
        for p in P_surf:
            ax.plot(p[0, :], p[1, :], color="C0", lw=1)
            ax.fill(p[0, :], p[1, :], color="C0")
    if params.model == "nominal":
        trajectory_marker_size = 3
    else:
        trajectory_marker_size = 0.5 if show_uncertainty else 4
    ax.plot(
        phi / rad_per_deg,
        theta / rad_per_deg,
        marker="x" if params.model == "nominal" else ".",
        linestyle="None",
        color="C0",
        label="Trajectory",
        ms=trajectory_marker_size,
    )

    ax.set_ylim(12, 45)

    if xaxis_label:
        ax.set_xlabel(r"Azimuth angle $\phi$ in deg", fontsize=label_font_size)
    if yaxis_label:
        ax.set_ylabel(r"Zenith angle $\theta$ in deg", fontsize=label_font_size)
    _style_axis_ticks(ax)

    model_title_text, param_text, _ = _compose_title(params)
    if model_title_text.startswith("Periodic "):
        model_title_text = model_title_text[len("Periodic "):]
    rendered_title = panel_title or model_title_text
    plain_title = f"{model_title_text} {param_text}" if param_text else model_title_text
    ax.set_title(rendered_title, fontsize=title_font_size)

    tf_avg_str = r"$\hat T_\mathrm{F}$" + f" = {TFavg:.2f} kN"
    annotation_kwargs = dict(
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=annotation_font_size,
        fontweight="bold",
        bbox=ANNOTATION_BOX_STYLE.copy(),
        zorder=10,
        clip_on=False,
    )
    ax.annotate(tf_avg_str, xy=(0.5, 0.95), **annotation_kwargs)
    return rendered_title, plain_title


def visualize_kite_results(
    params: KiteParams,
    X: np.ndarray,
    U: np.ndarray,
    P: list[np.ndarray] | None = None,
    title: str = "",
    ax=None,
    yaxis_label: bool = True,
    mark_initial_state: bool = True,
    objective_value: float | None = None,
    optimizer_converged: bool | None = None,
    save_path: Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Render the standalone towing-kite figure or draw into a supplied axis."""
    del title, objective_value, optimizer_converged

    with plt.style.context(STYLE_NAME):
        # Size standalone figures for half text width to keep labels legible.
        plot_style = thesis_plot_style(
            font_scale=1.15,
            width_fraction=0.49,
            aspect_ratio=0.8557692308,
        )
        created_figure = ax is None
        if created_figure:
            fig, ax = plt.subplots(figsize=plot_style["figsize"])
        else:
            fig = ax.figure

        rendered_title, plain_title = draw_kite_results(
            ax,
            params,
            X,
            U,
            P,
            yaxis_label=yaxis_label,
            mark_initial_state=mark_initial_state,
            title_font_size=plot_style["fontsize_larger"],
            label_font_size=plot_style["fontsize_smaller"],
            annotation_font_size=plot_style["fontsize_smaller"],
        )

        if created_figure:
            ax.set_title("")
            fig.set_size_inches(*plot_style["figsize"], forward=True)
            top_margin = _title_margin(fig, plot_style["fontsize_larger"], False)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - top_margin), pad=0.6)
            axis_bbox = ax.get_position()
            axis_center = axis_bbox.x0 + axis_bbox.width / 2
            title_y = min(axis_bbox.y1 + TITLE_Y_OFFSET, 0.995)
            fig.text(
                axis_center,
                title_y,
                rendered_title,
                ha="center",
                va="center",
                fontsize=plot_style["fontsize_larger"],
            )
        _set_default_filename(
            fig,
            plain_title,
            params.periodic,
        )
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.canvas.draw()
            fig.savefig(save_path)
        if created_figure:
            _maybe_show()
        return fig, ax


def plotPsiControlThrustOverTime(params: KiteParams, X: np.ndarray, U: np.ndarray, title: str = ""):
    latexify_plots(fontsize=FONT_SIZES["base"])
    DT = params.dt
    X_arr = _to_numpy_array(X)
    if X_arr.ndim == 1:
        raise ValueError("State trajectory must contain phi, theta, and psi.")
    if X_arr.shape[0] != 3 and X_arr.shape[1] == 3:
        X_arr = X_arr.T
    if X_arr.shape[0] != 3:
        raise ValueError("State trajectory must be shaped like other kite visualizations (3 x N+1).")

    phi = np.asarray(X_arr[0, :], dtype=float)
    theta = np.asarray(X_arr[1, :], dtype=float)
    psi = np.asarray(X_arr[2, :], dtype=float)

    state_samples = psi.size
    T = np.arange(state_samples) * DT

    U_arr = _to_numpy_array(U)
    if U_arr.ndim == 1:
        U_arr = U_arr.reshape(1, -1)
    elif U_arr.ndim == 2 and U_arr.shape[0] != 1 and U_arr.shape[1] == 1:
        U_arr = U_arr.T
    elif U_arr.ndim != 2:
        raise ValueError("Control trajectory must be a 2D array.")
    if U_arr.shape[0] != 1:
        raise ValueError("Kite problem expects a single control input shaped like (1, N).")

    control_values = np.asarray(U_arr[0, :], dtype=float)
    if control_values.size + 1 != state_samples:
        raise ValueError(
            f"Expected control horizon {state_samples - 1}, got {control_values.size}."
        )

    TF = []
    for k in range(control_values.size):
        thrust_value = params.thrust_force(theta=theta[k], phi=phi[k], u=control_values[k])
        thrust_value = _to_numpy_array(thrust_value)
        thrust_scalar = float(thrust_value.reshape(-1)[0]) if thrust_value.size else 0.0
        TF.append(thrust_scalar / 1000)

    plt.figure()
    ax = plt.subplot(3, 1, 1)
    plt.plot(T, psi / rad_per_deg)
    plt.ylabel(r"$\psi$ in deg", fontsize=FONT_SIZES["axes_label"])
    ax.set_xticklabels([])
    _style_axis_ticks(ax)

    ax = plt.subplot(3, 1, 2)
    plt.step(T, np.append(control_values, np.nan))
    plt.plot([T[0], T[-1]], [params.umin, params.umin], "r--")
    plt.plot([T[0], T[-1]], [params.umax, params.umax], "r--")
    plt.ylabel(r"control $u$", fontsize=FONT_SIZES["axes_label"])
    ax.set_xticklabels([])
    _style_axis_ticks(ax)

    ax = plt.subplot(3, 1, 3)
    plt.step(T, TF + [np.nan])
    plt.ylabel(r"thrust $T_F$ in kN", fontsize=FONT_SIZES["axes_label"])
    plt.xlabel(r"time $t$ in s", fontsize=FONT_SIZES["axes_label"])
    plt.title(title, fontsize=FONT_SIZES["axes_subtitle"])
    _style_axis_ticks(ax)
    _maybe_show()
