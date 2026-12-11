import os
import re
import shutil
import sys
from dataclasses import dataclass

import matplotlib

_DISPLAY_AVAILABLE = (
    sys.platform == "win32"
    or sys.platform == "darwin"
    or os.environ.get("DISPLAY") is not None
    or os.environ.get("WAYLAND_DISPLAY") is not None
)

_BACKEND_OVERRIDE = os.environ.get("VISUALIZE_BACKEND")
if _BACKEND_OVERRIDE:
    matplotlib.use(_BACKEND_OVERRIDE)
elif not _DISPLAY_AVAILABLE:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcsetup
from matplotlib.legend import Legend
from matplotlib.offsetbox import DrawingArea
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation

from src.utils import vecToSymm

_SHOW_PLOTS = _DISPLAY_AVAILABLE and matplotlib.get_backend() in rcsetup.interactive_bk

STYLE_NAME = "seaborn-v0_8-whitegrid"
FRAME_EDGE_COLOR = "#929292FF"
FRAME_LINEWIDTH = 0.9
BOX_FACE_COLOR = "white"
ANNOTATION_BOX_STYLE_NAME = "round,pad=0.3,rounding_size=0.12"
LEGEND_BOX_STYLE_NAME = "round,pad=0.0,rounding_size=0.12"
ANNOTATION_BOX_STYLE = dict(
    boxstyle=ANNOTATION_BOX_STYLE_NAME,
    fc=BOX_FACE_COLOR,
    ec=FRAME_EDGE_COLOR,
    lw=FRAME_LINEWIDTH,
    alpha=1.0,
)

FONT_SIZES = {
    "base": 12,
    "axes_title": 21,
    "param_text": 16,
    "axes_subtitle": 14,
    "axes_label": 14,
    "tick": 14,
    "legend": 11,
    "annotation": 11,
}

TITLE_MAP = {
    "nominal": "Nominal",
    "state_feedback": "State-Feedback",
    "riccati_zoro": "Riccati-ZORO",
}

TITLE_ACRONYMS = {
    "siro": "SIRO",
    "zoro": "ZORO",
}


@dataclass(frozen=True)
class ParamTextEntry:
    text: str
    color: str | None = None


def latexify_plots(fontsize: float = 12) -> None:
    """Apply a compact Matplotlib style that uses LaTeX when it is available."""
    text_usetex = True if shutil.which("latex") else False
    params = {
        "text.latex.preamble": r"\usepackage[T1]{fontenc} \usepackage{lmodern} \usepackage{gensymb} \usepackage{amsmath, amssymb}",
        "font.size": fontsize,
        "axes.titlesize": fontsize,
        "text.usetex": text_usetex,
        "font.family": "serif",
    }
    matplotlib.rcParams.update(params)


def thesis_plot_style(
    *,
    fontsize_larger: float = 12.0,
    fontsize_smaller: float = 10.0,
    font_scale: float = 1.0,
    textwidth_cm: float = 15.0,
    width_fraction: float = 0.92,
    aspect_ratio: float = 7.4 / 10.4,
) -> dict:
    scaled_fontsize_larger = fontsize_larger * font_scale
    scaled_fontsize_smaller = fontsize_smaller * font_scale

    latexify_plots(fontsize=scaled_fontsize_larger)
    colour = "#00000067"
    matplotlib.rcParams.update(
        {
            "font.size": scaled_fontsize_larger,
            "axes.titlesize": scaled_fontsize_larger,
            "axes.labelsize": scaled_fontsize_smaller,
            "xtick.labelsize": scaled_fontsize_smaller,
            "ytick.labelsize": scaled_fontsize_smaller,
            "legend.fontsize": scaled_fontsize_smaller - 1,
            "axes.edgecolor": colour,
            "axes.linewidth": 0.9,
            "legend.edgecolor": colour,
            "legend.facecolor": "white",
            "legend.framealpha": 1.0,
            "grid.alpha": 0.15,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.format": "pdf",
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
            "savefig.dpi": 600,
        }
    )

    figure_width_in = (textwidth_cm / 2.54) * width_fraction
    figure_height_in = figure_width_in * aspect_ratio
    return {
        "figsize": (figure_width_in, figure_height_in),
        "fontsize_larger": scaled_fontsize_larger,
        "fontsize_smaller": scaled_fontsize_smaller,
    }


def ieee_paper_plot_style(*, aspect_ratio: float = 0.26) -> dict:
    """Configure a full-width IEEEtran figure using the paper's typography."""
    text_usetex = shutil.which("latex") is not None
    matplotlib.rcParams.update(
        {
            "text.usetex": text_usetex,
            "text.latex.preamble": (
                r"\usepackage[T1]{fontenc}"
                r"\renewcommand{\rmdefault}{ptm}"
                r"\usepackage{amsmath,amssymb}"
            ),
            "font.family": "serif",
            "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 10.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 10.0,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            "grid.alpha": 0.15,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.format": "pdf",
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
            "savefig.dpi": 600,
        }
    )
    figure_width_in = 43.0 * 12.0 / 72.27
    return {
        "figsize": (figure_width_in, figure_width_in * aspect_ratio),
        "title_fontsize": 10.0,
        "label_fontsize": 10.0,
        "annotation_fontsize": 10.0,
    }


def style_legend(legend: Legend | None) -> Legend | None:
    if legend is None:
        return None

    frame = legend.get_frame()
    frame.set_boxstyle(LEGEND_BOX_STYLE_NAME)
    frame.set_linewidth(FRAME_LINEWIDTH)
    frame.set_edgecolor(FRAME_EDGE_COLOR)
    frame.set_facecolor(BOX_FACE_COLOR)
    frame.set_alpha(1.0)
    return legend


def style_paper_axis(ax: plt.Axes, *, strong_grid: bool = False, log_y: bool = False) -> None:
    """Use the ticks and grid of the paper's original drone figure generator."""
    ax.tick_params(axis="both", which="major", color=FRAME_EDGE_COLOR, length=4.0, width=0.9)
    ax.tick_params(axis="both", which="minor", color=FRAME_EDGE_COLOR, length=2.5, width=0.7)
    if strong_grid:
        ax.grid(True, which="major", linewidth=0.7, alpha=0.28)
    else:
        ax.grid(True)
    if log_y:
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="y", which="minor", left=True)
        ax.grid(True, which="minor", axis="y", linewidth=0.45, alpha=0.18)


def paper_legend(ax: plt.Axes, **kwargs) -> Legend:
    """Reproduce the paper's boxed legend, including symbol alignment."""
    legend = ax.legend(
        frameon=True, fancybox=True, framealpha=ANNOTATION_BOX_STYLE["alpha"],
        facecolor=ANNOTATION_BOX_STYLE["fc"], edgecolor=ANNOTATION_BOX_STYLE["ec"],
        borderpad=0.35, labelspacing=0.3, handlelength=1.5, handletextpad=0.5,
        **kwargs,
    )
    legend.get_frame().set_boxstyle(LEGEND_BOX_STYLE_NAME)
    legend.get_frame().set_linewidth(ANNOTATION_BOX_STYLE["lw"])
    shift = ScaledTranslation(0.0, -0.6 / 72.0, ax.figure.dpi_scale_trans)

    def shift_symbols(box: object) -> None:
        if isinstance(box, DrawingArea):
            for artist in box.get_children():
                artist.set_transform(artist.get_transform() + shift)
        elif hasattr(box, "get_children"):
            for child in box.get_children():
                shift_symbols(child)

    shift_symbols(legend._legend_box)
    return legend


def _maybe_show() -> None:
    if os.getenv("VISUALIZE_SHOW", "1") == "0":
        return
    if not _SHOW_PLOTS:
        return

    block = os.getenv("VISUALIZE_BLOCK", "1") != "0"
    if block:
        plt.show(block=True)
    else:
        plt.show(block=False)
        plt.pause(0.1)


def _fmt_compact(value: float) -> str:
    value = float(value)
    abs_value = abs(value)
    if abs_value >= 1e3 or (abs_value > 0 and abs_value < 1e-2):
        formatted = f"{value:.2e}"
        mantissa, exp = formatted.split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        exp = exp.replace("+", "").lstrip("0") or "0"
        return f"{mantissa}e{exp}"
    formatted = f"{value:.2f}"
    return formatted.rstrip("0").rstrip(".")


def _apply_title_acronyms(title: str) -> str:
    for keyword, replacement in TITLE_ACRONYMS.items():
        title = re.sub(rf"(?i)\b{re.escape(keyword)}\b", replacement, title)
    return title


def _compose_title(model_params) -> tuple[str, str | None, list[ParamTextEntry]]:
    raw_model_key = model_params.model.lower()
    fallback_title = model_params.model.replace("_", " ").title()
    model_title = _apply_title_acronyms(TITLE_MAP.get(raw_model_key, fallback_title))

    param_entries: list[ParamTextEntry] = []
    delta_t_value = getattr(model_params, "dt", None)
    if delta_t_value is not None:
        param_entries.append(ParamTextEntry(rf"$\Delta t$ = {_fmt_compact(delta_t_value)}s"))

    if raw_model_key != "nominal":
        riccati_step_regu = getattr(model_params, "riccati_step_regu", None)
        nominal_step_regu = getattr(model_params, "nominal_step_regu", None)
        if riccati_step_regu is not None and ("riccati" in raw_model_key or "siro" in raw_model_key):
            param_entries.append(ParamTextEntry(rf"$\epsilon_{{Ric}}$ = {_fmt_compact(riccati_step_regu)}"))
        if nominal_step_regu is not None and ("riccati" in raw_model_key or "siro" in raw_model_key):
            param_entries.append(ParamTextEntry(rf"$\epsilon_{{nom}}$ = {_fmt_compact(nominal_step_regu)}"))

    if getattr(model_params, "periodic", False):
        model_title = f"Periodic {model_title}"

    param_text = None
    if param_entries:
        param_text = f"({', '.join(entry.text for entry in param_entries)})"
    return model_title, param_text, param_entries


def _set_default_filename(fig, title: str, periodic: bool, filename_prefix: str = "kite") -> None:
    safe_title = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
    suffixes = []
    if periodic:
        suffixes.append("periodic")
    suffix = "_" + "_".join(suffixes) if suffixes else ""
    fig._publication_default_filename = f"{filename_prefix}_{safe_title}{suffix}.pdf"


def _to_numpy_array(value) -> np.ndarray:
    if hasattr(value, "full"):
        value = value.full()
    return np.asarray(value, dtype=float)


def _covariance_from_flat_vector(vector: np.ndarray, state_dim: int) -> np.ndarray:
    array = _to_numpy_array(vector).reshape(-1)
    lower_len = state_dim * (state_dim + 1) // 2
    if array.size == lower_len:
        matrix = vecToSymm(array, state_dim)
    elif array.size == state_dim * state_dim:
        matrix = array.reshape((state_dim, state_dim))
    else:
        raise ValueError(
            f"Unsupported covariance vector length {array.size}; expected {lower_len} or {state_dim * state_dim}."
        )
    matrix = _to_numpy_array(matrix)
    return 0.5 * (matrix + matrix.T)
