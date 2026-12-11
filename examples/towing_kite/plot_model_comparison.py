"""Solve and plot the four periodic towing-kite models side by side."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.towing_kite.main import KiteRunResult, Scenario, build_kite_params, solve_kite
from examples.towing_kite.plot import draw_kite_results
from src.experiment_utils import environment_record
from src.visualizations_general import STYLE_NAME, ieee_paper_plot_style

MODEL_PANELS = (
    ("nominal", "Nominal"),
    ("SIRO", "SIRO"),
    ("RICCATI_ZORO", "Riccati-ZORO adapt. Hess."),
    ("RICCATI_ZORO_FIXED_WEIGHTS", "Riccati-ZORO const. Hess."),
)


def solve_comparison() -> list[KiteRunResult]:
    """Solve all panels with the publication's shared periodic configuration."""
    results = []
    for model, panel_title in MODEL_PANELS:
        print(f"\nSolving {panel_title}...")
        result = solve_kite(build_kite_params(Scenario(model=model, periodic=True)))
        if not result.success or not result.diagnostics["feasible"]:
            raise RuntimeError(f"Towing-kite solve failed or is infeasible for model {model}: {result.diagnostics}")
        results.append(result)
        print(f"Converged in {result.solve_time:.3f} s, objective={result.objective_value}.")
    return results


def plot_comparison(
    results: list[KiteRunResult], output_path: Path,
) -> plt.Figure:
    """Save the four trajectories as a full-width IEEE paper figure."""
    if len(results) != len(MODEL_PANELS):
        raise ValueError(f"Expected {len(MODEL_PANELS)} results, got {len(results)}.")

    with plt.style.context(STYLE_NAME):
        style = ieee_paper_plot_style()
        # This is the actual width of the paper's saved four-panel PDF.
        fig, axes = plt.subplots(
            1, len(MODEL_PANELS), figsize=(7.13, 1.85), sharex=True, sharey=True,
        )
        for ax, result, (model, panel_title) in zip(axes, results, MODEL_PANELS):
            if result.params.model != model:
                raise ValueError(f"Expected result for {model}, got {result.params.model}.")
            draw_kite_results(
                ax, result.params, result.X, result.U, result.P,
                panel_title=panel_title,
                xaxis_label=False,
                yaxis_label=False,
                mark_initial_state=not result.params.periodic,
                title_font_size=style["title_fontsize"],
                label_font_size=style["label_fontsize"],
                annotation_font_size=style["annotation_fontsize"],
            )

        fig.supxlabel(
            r"azimuth angle $\phi$ in deg", x=0.54, y=0.045,
            fontsize=style["label_fontsize"],
        )
        fig.supylabel(
            r"zenith angle $\theta$ in deg", x=0.012, y=0.52,
            fontsize=style["label_fontsize"],
        )
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.27, top=0.86, wspace=0.0)
        fig.canvas.draw()
        tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        vertical_padding = 1.0 / 72.0
        save_bbox = Bbox.from_extents(
            0.0,
            max(0.0, tight_bbox.y0 - vertical_padding),
            fig.get_figwidth(),
            min(fig.get_figheight(), tight_bbox.y1 + vertical_padding),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches=save_bbox, pad_inches=0.0)
    ieee_paper_plot_style()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "tmp" / "kite_model_comparison.pdf",
        help="Output path (default: tmp/kite_model_comparison.pdf in the code directory).",
    )
    parser.add_argument("--show", action="store_true", help="Show the comparison after saving it.")
    parser.add_argument(
        "--full-period-labels", action="store_true",
        help="Use full-period objective labels (the default, retained for command compatibility).",
    )
    args = parser.parse_args()
    results = solve_comparison()
    plot_comparison(results, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps([
            {
                "model": result.params.model, "success": result.success,
                "solve_time_s": result.solve_time,
                "mean_thrust_kN": -result.objective_value / 1000,
                "displayed_thrust_stages": result.params.N,
                "displayed_mean_thrust_kN": -result.objective_value / 1000,
                **result.diagnostics, **environment_record(result.params),
            }
            for result in results
        ], indent=2, default=lambda value: value.tolist()), encoding="utf-8",
    )
    print(f"Saved comparison to {args.output.resolve()}.")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
