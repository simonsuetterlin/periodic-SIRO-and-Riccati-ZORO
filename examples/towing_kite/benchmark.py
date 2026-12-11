"""Record the kite convergence, objective, iteration, and timing claims in Section V.B."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.towing_kite.main import SCENARIOS, build_kite_params, solve_kite  # noqa: E402
from src.experiment_utils import environment_record, write_records  # noqa: E402

PAPER_SCENARIOS = (
    "state_feedback_periodic",
    "siro_periodic",
    "riccati_zoro_periodic",
    "riccati_zoro_constant_periodic",
    "no_feedback_nonperiodic",
)


def summarize(rows: list[dict], scenarios: list[str]) -> dict:
    summary = {}
    for scenario in scenarios:
        attempts = [row for row in rows if row["scenario"] == scenario]
        samples = [row for row in attempts if row["accepted"]]
        computation_times = [row["computation_time_s"] for row in samples]
        summary[scenario] = {
            "attempts": len(attempts),
            "solver_successes": sum(row["success"] for row in attempts),
            "accepted": len(samples),
            "mean_s": float(np.mean(computation_times)) if computation_times else None,
            "std_s": float(np.std(computation_times, ddof=0)) if computation_times else None,
            "mean_thrust_kN": float(np.mean([row["mean_thrust_kN"] for row in samples])) if samples else None,
            "outer_iterations": [row["outer_iterations"] for row in samples if "outer_iterations" in row],
        }
    return summary


def run_benchmark(scenarios: list[str], runs: int, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    settings = {
        "runs": runs, "standard_deviation_ddof": 0,
        "timer": (
            "Computation time is the wall time around solver.solve() plus any separate "
            "nominal initialization solve. Internal initialization is included. "
            "Solver construction, initial-guess preparation, post-solve checks and plots are excluded."
        ),
        "configurations": {
            name: environment_record(build_kite_params(SCENARIOS[name])) for name in scenarios
        },
    }
    (output_dir / "settings.json").write_text(
        json.dumps(settings, indent=2, default=lambda value: value.tolist()), encoding="utf-8",
    )
    rows = []
    # Construct a fresh solver on each attempt and interleave methods by round.
    for run in range(1, runs + 1):
        for scenario in scenarios:
            log_path = log_dir / f"{scenario}_{run}.log"
            row = dict(
                scenario=scenario, run=run, success=False, accepted=False,
                solve_time_s=None, initialization_time_s=None, computation_time_s=None,
                objective_value=None, mean_thrust_kN=None, error="",
                log=str(log_path.relative_to(output_dir)),
            )
            with log_path.open("w", encoding="utf-8") as log:
                try:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        result = solve_kite(build_kite_params(SCENARIOS[scenario]))
                    row.update(
                        success=result.success,
                        accepted=result.success and result.diagnostics["feasible"],
                        solve_time_s=result.solve_time,
                        initialization_time_s=result.initialization_time,
                        computation_time_s=result.computation_time,
                        objective_value=result.objective_value,
                        mean_thrust_kN=-result.objective_value / 1000,
                        **result.diagnostics,
                    )
                except Exception as exc:
                    row["error"] = repr(exc)
                    print(repr(exc), file=log)
            rows.append(row)
            write_records(rows, output_dir / "runs.csv")
            print(f"{scenario}, run {run}/{runs}: success={row['success']}, accepted={row['accepted']}, computation_time={row['computation_time_s']} s, thrust={row['mean_thrust_kN']} kN", flush=True)
    summary = summarize(rows, scenarios)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for scenario, stats in summary.items():
        if stats["accepted"]:
            print(f"{scenario}: {stats['mean_s']:.6f} ± {stats['std_s']:.6f} s, {stats['accepted']}/{stats['attempts']} accepted, thrust={stats['mean_thrust_kN']:.6f} kN, outer iterations={stats['outer_iterations']}")
        else:
            print(f"{scenario}: 0/{stats['attempts']} accepted, {stats['solver_successes']} solver successes. See runs.csv and logs/.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios", nargs="+", choices=(*PAPER_SCENARIOS, "state_feedback_qr_periodic"),
        default=PAPER_SCENARIOS,
    )
    parser.add_argument("--runs", type=int, default=10, help="Attempts per scenario (paper: 10).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tmp" / "kite_benchmark")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    run_benchmark(list(dict.fromkeys(args.scenarios)), args.runs, args.output_dir)


if __name__ == "__main__":
    main()
