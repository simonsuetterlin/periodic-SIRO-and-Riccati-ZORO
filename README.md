# SIRO and Riccati-ZORO for Periodic Stochastic Optimal Control

This repository contains the Python/CasADi implementation and both examples used in the publication: a planar drone and a towing kite.

## Repository Structure

```text
src/
  ocp_description.py          # Symbolic OCP container
  solver_nominal_ocp.py       # Nominal deterministic OCP solver
  solver_riccati_zoro.py      # SIRO and Riccati-ZORO implementations
  solver_stochastic_ocp.py    # Direct stochastic IPOPT formulation
  experiment_utils.py        # Feasibility checks and experiment records
  utils.py                    # Helper functions
  visualizations_general.py   # Plotting helpers

examples/
  drone/
    setup_model.py            # Drone dynamics, reference, constraints, and parameters
    plot.py                   # Trajectory, state, and benchmark plots
    main.py                   # Individual scenarios
    benchmark.py              # Flight-area sweep and figures used in paper
  towing_kite/
    setup_model.py            # Dynamics, constraints, costs, and parameters
    plot.py                   # Visualization
    main.py                   # Individual scenarios and timing summary
    benchmark.py              # Convergence, objective, iteration, and timing results
    plot_model_comparison.py  # Four periodic trajectories side by side

data/                         # Archived measurements for Figure 2
```

## Installation

Use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The implementation uses IPOPT through CasADi.
The requirements pin the versions verified against the paper's saved PDFs.
Exact paper typography also uses a LaTeX installation with T1 font encoding, Times (`ptm`), `amsmath`, and `amssymb`.

## Reproduce the results in paper order

Run all commands from this `code` directory after installation.
The paper benchmarks use direct IPOPT with QR covariance propagation, a feedback-gain penalty, and initialization from a nominal solve.

1. **Section V.A, Figure 2: planar-drone objective and convergence-time sweep.**
   Replot Figure 2 from the bundled QR sweep measurements.

   ```bash
   python -m examples.drone.benchmark --paper-data --output-dir tmp/paper/drone
   ```

   To collect new timings, run five attempts for each method at all nine distances from -0.02 to 0.06 m.

   ```bash
   python -m examples.drone.benchmark --runs 5 --skip-trajectory \
     --models nominal state_feedback_qr SIRO RICCATI_ZORO RICCATI_ZORO_FIXED_WEIGHTS \
     --output-dir tmp/paper/drone
   ```

   Both commands produce `convergence_time_vs_flight_area.pdf`.
   A fresh benchmark also produces `convergence_times.csv` and `settings.json`.
   The bundled [QR sweep data and settings](data/README.md) record all 225 attempts used for Figure 2.

2. **Section V.A, Figure 3: adaptive-Hessian Riccati-ZORO trajectory at d = -0.02 m.**

   ```bash
   python -m examples.drone.benchmark --trajectory-only --output-dir tmp/paper/drone
   ```

   Outputs: `sample_trajectory.pdf` and `sample_trajectory.json`.

3. **Section V.B, Figure 4: four periodic towing-kite trajectories and thrust values.**

   ```bash
   python -m examples.towing_kite.plot_model_comparison --output tmp/paper/kite/kite_model_comparison.pdf
   ```

   The four panels are nominal, SIRO, adaptive-Hessian Riccati-ZORO, and constant-Hessian Riccati-ZORO.
   The initial zenith angle is fixed to 20 degrees in all four periodic configurations.
   A JSON file beside the PDF records objective values, displayed annotation values, feasibility checks, parameters, and software versions.
   Append `--show` to display the figure.
   Use `--output PATH` to choose its destination, which defaults to `tmp/kite_model_comparison.pdf`.

4. **Section V.B, ten-run timing comparison for periodic QR IPOPT, SIRO, and both Riccati-ZORO variants.**

   ```bash
   python -m examples.towing_kite.benchmark --runs 10 \
     --scenarios state_feedback_qr_periodic siro_periodic riccati_zoro_periodic riccati_zoro_constant_periodic \
     --output-dir tmp/paper/kite/periodic
   ```

   Outputs: `runs.csv`, `summary.json`, `settings.json`, and per-attempt solver logs in `logs/`.
   `outer_iterations` records SIRO/Riccati-ZORO iterations.
   `ipopt_iterations` is the iteration count of the direct IPOPT solve or the final nominal subproblem.


## Run Configurations

Both examples use the same scenario names: choose a method from the table and append `_nonperiodic` or `_periodic`.

| Scenario prefix | Method |
| --- | --- |
| `nominal` | Nominal OCP |
| `no_feedback` | No-feedback IPOPT |
| `state_feedback` | State-feedback IPOPT |
| `siro` | SIRO |
| `riccati_zoro` | Riccati-ZORO, adaptive Hessian |
| `riccati_zoro_constant` | Riccati-ZORO, constant Hessian |

Use `python -m examples.drone.main` or `python -m examples.towing_kite.main` with `--scenario NAME` to run one configuration.
Both runners accept `--runs N` for repeated attempts and `--no-plots` to suppress plots.

Both examples also provide `state_feedback_qr_periodic` using QR propagation of the covariance factors in the direct state-feedback IPOPT solver.

### Planar drone

```bash
python -m examples.drone.main --scenario riccati_zoro_periodic --distance -0.02
python -m examples.drone.main --scenario nominal_nonperiodic --no-plots
python -m examples.drone.main --scenario state_feedback_qr_periodic --no-plots
python -m examples.drone.main --all --no-plots
```

`--distance` sets the flight-area offset in metres for periodic scenarios (default: −0.02).

### Towing kite

```bash
python -m examples.towing_kite.main --scenario riccati_zoro_periodic
python -m examples.towing_kite.main --scenario nominal_nonperiodic --no-plots
python -m examples.towing_kite.main --scenario state_feedback_qr_periodic --no-plots
python -m examples.towing_kite.main --all --runs 10 --no-plots
```

`--all` omits `state_feedback_nonperiodic`, `no_feedback_periodic`, and `state_feedback_periodic`, which failed to converge with the default settings.
These scenarios remain available through `--scenario`.

To benchmark the periodic QR configuration with ten attempts and save the timing and feasibility results, run

```bash
python -m examples.towing_kite.benchmark --scenarios state_feedback_qr_periodic --runs 10 --output-dir tmp/paper/kite/periodic_qr
```

## Advanced Settings

Edit `build_drone_params` or `build_kite_params` in the corresponding `examples/<example>/main.py` to change the horizon, noise levels, and regularization.
IPOPT options are set in `solve_scenario` for the drone and `solve_kite` for the kite.
Edit the corresponding `setup_model.py` to change dynamics, costs, constraints, or the OCP definition.
