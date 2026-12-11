"""Plots for the planar-drone trajectory and flight-area benchmark."""

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from scipy.stats import norm

from examples.drone.setup_model import DroneParams
from src.utils import vecToSymm
from src.visualizations_general import STYLE_NAME, ieee_paper_plot_style, paper_legend, style_paper_axis

MODEL_LABELS = {
    "nominal": "Nominal",
    "state_feedback": "IPOPT",
    "state_feedback_qr": "IPOPT",
    "SIRO": "SIRO",
    "RICCATI_ZORO": "Riccati-ZORO adapt. Hess.",
    "RICCATI_ZORO_FIXED_WEIGHTS": "Riccati-ZORO const. Hess.",
}


def _covariance_matrices(P, nx: int) -> list[np.ndarray] | None:
    if P is None:
        return None
    if isinstance(P, list):
        return [np.asarray(matrix, dtype=float) for matrix in P]
    array = np.asarray(P, dtype=float)
    if array.ndim == 3:
        return [array[:, :, k] for k in range(array.shape[2])]
    if array.ndim != 2:
        return None
    if array.shape == (nx, nx):
        return [array]
    packed = nx * (nx + 1) // 2
    if array.shape[0] == packed:
        return [
            np.asarray(vecToSymm(array[:, k], nx), dtype=float)
            for k in range(array.shape[1])
        ]
    if array.shape[1] == packed:
        return [
            np.asarray(vecToSymm(array[k], nx), dtype=float)
            for k in range(array.shape[0])
        ]
    return None


def plot_spatial_trajectory(
    params: DroneParams,
    X: np.ndarray,
    P=None,
    *,
    ax: plt.Axes | None = None,
    ellipse_stride: int = 1,
    output: Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Draw the reference, flight region, solution, and position uncertainty."""
    with plt.style.context(STYLE_NAME):
        paper_style = ieee_paper_plot_style()
        if ax is None:
            width = paper_style["figsize"][0] / 2.0
            fig, ax = plt.subplots(figsize=(width, 0.69 * width), layout="constrained")
        else:
            fig = ax.figure
        reference = params.reference_trajectory()
        ax.plot(X[0], X[1], "o-", color="tab:blue", markersize=3, label="trajectory")
        ax.plot(reference[0], reference[1], "--", color="tab:orange", label="reference")
        if params.periodic and params.flight_area_distance is not None:
            left, right, lower, upper = params.flight_area_bounds()
            ax.add_patch(
                patches.Rectangle(
                    (left, lower),
                    right - left,
                    upper - lower,
                    fill=False,
                    edgecolor="tab:red",
                    linestyle=":",
                    linewidth=1.2,
                    label="flight-area limits",
                )
            )

        covariances = _covariance_matrices(P, X.shape[0])
        if covariances is not None:
            sigma = float(norm.ppf(1.0 - params.violation_probability))
            circle = np.linspace(0, 2 * np.pi, 80)
            directions = np.vstack((np.cos(circle), np.sin(circle)))
            for k in range(
                0, min(len(covariances), X.shape[1]), max(1, ellipse_stride)
            ):
                eigenvalues, eigenvectors = np.linalg.eigh(covariances[k][:2, :2])
                surface = X[:2, k, None] + sigma * (
                    eigenvectors
                    @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
                    @ directions
                )
                ax.plot(
                    surface[0],
                    surface[1],
                    color="tab:blue",
                    alpha=0.45,
                    linewidth=1,
                    label=rf"${sigma:.2f}\sigma$ uncertainty" if k == 0 else None,
                )
        if not params.periodic:
            ax.axhline(
                params.pz_min, color="tab:red", linestyle=":", label="height limits"
            )
            ax.axhline(params.pz_max, color="tab:red", linestyle=":")
        ax.set(xlabel=r"$p_{\mathrm{x}}$ in m", ylabel=r"$p_{\mathrm{z}}$ in m")
        ax.set_aspect("equal", adjustable="datalim")
        style_paper_axis(ax)
        handles, labels = ax.get_legend_handles_labels()
        handles = [
            Line2D([], [], color="tab:red", linestyle=":", linewidth=1.2)
            if label == "flight-area limits" else handle
            for handle, label in zip(handles, labels)
        ]
        paper_legend(
            ax, handles=handles, labels=labels,
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2,
            fontsize=paper_style["annotation_fontsize"] * 0.8,
        )
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output)
    # Keep the TeX configuration for later interactive redraws and savefig calls.
    ieee_paper_plot_style()
    return fig, ax


def plot_time_series(
    params: DroneParams, X: np.ndarray, U: np.ndarray
) -> tuple[plt.Figure, np.ndarray]:
    """Show the six states and two rotor thrusts over the horizon."""
    time_x = np.arange(params.N + 1) * params.dt
    with plt.style.context(STYLE_NAME):
        fig, axes = plt.subplots(
            4, 1, figsize=(8, 8), sharex=True, layout="constrained"
        )
        for index, label in ((0, "$p_x$"), (1, "$p_z$")):
            axes[0].plot(time_x, X[index], label=label)
        for index, label in ((2, "$v_x$"), (3, "$v_z$")):
            axes[1].plot(time_x, X[index], label=label)
        axes[2].plot(time_x, X[4], label="pitch")
        axes[2].plot(time_x, X[5], label="pitch rate")
        axes[3].step(time_x, np.r_[U[0], np.nan], where="post", label="left thrust")
        axes[3].step(time_x, np.r_[U[1], np.nan], where="post", label="right thrust")
        for axis in axes:
            axis.legend(fontsize="small")
            axis.grid(True)
        axes[-1].set_xlabel("time in s")
    return fig, axes


def plot_flight_area_summary(
    rows: list[dict], distances: list[float], models: list[str], output: Path
) -> None:
    """Plot mean objective and solve time, leaving unsuccessful cases blank."""
    with plt.style.context(STYLE_NAME):
        paper_style = ieee_paper_plot_style()
        width = paper_style["figsize"][0] / 2.0
        fig, (objective_ax, time_ax) = plt.subplots(
            2, 1, figsize=(width, 0.955 * width), sharex=True,
            gridspec_kw={"height_ratios": (1.0, 1.0)}, layout="constrained",
        )
        for index, model in enumerate(models):
            means = []
            times = []
            for distance in distances:
                samples = [
                    row
                    for row in rows
                    if row["model"] == model and row["flight_area_distance"] == distance
                    and row.get("accepted", row.get("success", True))
                    and row["convergence_time_s"] is not None
                ]
                objectives = [
                    row["objective_value"]
                    for row in samples
                    if row["objective_value"] is not None
                ]
                means.append(np.mean(objectives) if objectives else np.nan)
                times.append(
                    np.mean([row["convergence_time_s"] for row in samples])
                    if samples
                    else np.nan
                )
            style = dict(color=f"C{index}", marker="o", markersize=4)
            objective_ax.plot(
                distances, means, label=MODEL_LABELS.get(model, model), **style
            )
            time_ax.plot(distances, times, **style)
        objective_ax.set_ylabel("objective value")
        time_ax.set_ylabel("convergence time in s")
        time_ax.set_xlabel(r"flight-area offset $d$ in m")
        time_ax.set_yscale("log")
        paper_legend(objective_ax, loc="upper right", fontsize=paper_style["annotation_fontsize"] * 0.8, ncols=2)
        objective_ax.tick_params(axis="x", which="both", bottom=True, labelbottom=False)
        for axis in (objective_ax, time_ax):
            style_paper_axis(axis, strong_grid=True, log_y=axis is time_ax)
            axis.margins(x=0)
        time_ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=10))
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)
