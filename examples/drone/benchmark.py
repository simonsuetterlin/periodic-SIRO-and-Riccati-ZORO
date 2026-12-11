"""Reproduce the publication's flight-area sweep and sample trajectory."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.drone.main import solve_scenario  # noqa: E402
from examples.drone.plot import plot_flight_area_summary, plot_spatial_trajectory  # noqa: E402
from examples.drone.setup_model import RK4_SUBSTEPS  # noqa: E402
from src.experiment_utils import environment_record, write_records  # noqa: E402

DISTANCES = (-0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)
MODELS = (
    "nominal",
    "state_feedback",
    "SIRO",
    "RICCATI_ZORO",
    "RICCATI_ZORO_FIXED_WEIGHTS",
)
SCENARIO_NAMES = {
    "nominal": "nominal_periodic",
    "state_feedback": "state_feedback_periodic",
    "state_feedback_qr": "state_feedback_qr_periodic",
    "SIRO": "siro_periodic",
    "RICCATI_ZORO": "riccati_zoro_periodic",
    "RICCATI_ZORO_FIXED_WEIGHTS": "riccati_zoro_constant_periodic",
}


def run_sweep(
    distances: list[float], models: list[str], runs: int, output: Path | None = None,
) -> list[dict]:
    rows = []
    for model in models:
        for distance in distances:
            for run in range(1, runs + 1):
                row = dict(
                    model=model, flight_area_distance=distance, run=run,
                    convergence_time_s=None, solve_time_s=None, initialization_time_s=None,
                    objective_value=None,
                    rk4_substeps=RK4_SUBSTEPS, success=False, accepted=False,
                    error="",
                )
                try:
                    result = solve_scenario(SCENARIO_NAMES[model], distance)
                    row.update(
                        convergence_time_s=result.computation_time,
                        solve_time_s=result.solve_time,
                        initialization_time_s=result.initialization_time,
                        objective_value=result.objective_value,
                        success=result.success,
                        accepted=result.success and result.diagnostics["feasible"],
                        **result.diagnostics,
                    )
                    print(
                        f"{model}, d={distance:g}, run {run}: "
                        f"converged={result.success}, feasible={row['feasible']}, "
                        f"objective={result.objective_value}, computation_time={result.computation_time:.3f} s"
                    )
                except Exception as exc:
                    print(f"{model}, d={distance:g}, run {run}: failed: {exc!r}")
                    row["error"] = repr(exc)
                rows.append(row)
                if output is not None:
                    write_csv(rows, output)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    write_records(rows, path)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row.get("rk4_substeps") and int(row["rk4_substeps"]) != RK4_SUBSTEPS:
            raise ValueError("CSV uses a different number of RK4 substeps")
    return [
        dict(
            model=row["model"],
            flight_area_distance=float(row["flight_area_distance"]),
            run=int(row["run"]),
            convergence_time_s=float(row["convergence_time_s"]) if row["convergence_time_s"] else None,
            objective_value=float(row["objective_value"])
            if row["objective_value"]
            else None,
            accepted=row.get("accepted", "True").lower() == "true",
        )
        for row in rows
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distances",
        type=float,
        nargs="+",
        help="Offsets in metres (default: paper sweep).",
    )
    parser.add_argument(
        "--models", choices=SCENARIO_NAMES, nargs="+",
        help="Models to run or plot. Fresh sweeps default to the covariance-matrix IPOPT formulation.",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "tmp" / "drone_flight_area_sweep"
    )
    parser.add_argument(
        "--plot-csv", type=Path, help="Plot prior CSV data without solving again."
    )
    parser.add_argument(
        "--paper-data", action="store_true",
        help="Replot Figure 2 from the bundled measurements used in the paper.",
    )
    parser.add_argument(
        "--skip-trajectory", action="store_true", help="Skip the d=-0.02 sample solve."
    )
    parser.add_argument(
        "--trajectory-only", action="store_true", help="Only solve and save Figure 3 at d=-0.02."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be positive")
    if args.paper_data:
        if args.plot_csv or args.trajectory_only:
            raise ValueError("--paper-data cannot be combined with --plot-csv or --trajectory-only")
        args.plot_csv = ROOT / "data" / "drone_qr_convergence_times.csv"
    if args.trajectory_only and (args.plot_csv or args.skip_trajectory):
        raise ValueError("--trajectory-only cannot be combined with --plot-csv or --skip-trajectory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.trajectory_only:
        save_sample_trajectory(args.output_dir)
        return
    if args.plot_csv:
        rows = read_csv(args.plot_csv)
        distances = sorted(
            set(args.distances or (row["flight_area_distance"] for row in rows))
        )
        models = list(dict.fromkeys(args.models or (row["model"] for row in rows)))
    else:
        distances = sorted(set(args.distances or DISTANCES))
        models = list(dict.fromkeys(args.models or MODELS))
        from examples.drone.main import SCENARIOS, build_drone_params

        settings = {
            "distances": distances, "models": models, "runs": args.runs,
            "timer": (
                "The convergence_time_s column sums solver.solve() and any separate nominal solve "
                "and periodic LQR initialization. Internal nominal initialization is included. "
                "Solver construction, reference-guess preparation, post-solve checks and plots are excluded."
            ),
            "configurations": {
                model: environment_record(build_drone_params(SCENARIOS[SCENARIO_NAMES[model]]))
                for model in models
            },
        }
        (args.output_dir / "settings.json").write_text(
            json.dumps(settings, indent=2, default=lambda value: value.tolist()), encoding="utf-8",
        )
        rows = run_sweep(distances, models, args.runs, args.output_dir / "convergence_times.csv")
    if rows:
        plot_flight_area_summary(
            rows,
            distances,
            models,
            args.output_dir / "convergence_time_vs_flight_area.pdf",
        )
    if not args.plot_csv and not args.skip_trajectory:
        save_sample_trajectory(args.output_dir)


def save_sample_trajectory(output_dir: Path) -> None:
    result = solve_scenario("riccati_zoro_periodic", -0.02)
    (output_dir / "sample_trajectory.json").write_text(
        json.dumps({"success": result.success, **result.diagnostics}, indent=2), encoding="utf-8",
    )
    if not result.success or not result.diagnostics["feasible"]:
        raise RuntimeError("Sample Riccati-ZORO trajectory did not converge to a feasible solution")
    fig, _ = plot_spatial_trajectory(result.params, result.X, result.P, output=output_dir / "sample_trajectory.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
