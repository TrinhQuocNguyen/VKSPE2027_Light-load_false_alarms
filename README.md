# Current-sensor offset and light-load false alarms in open-switch fault detection

Simulation and analysis code for the paper

> Q.-T. Nguyen, V.-S. Le, D.-V.-B. Le and V.-P. Le, "Current-sensor offset and light-load false alarms in normalized open-switch fault detection: a simulation study of an absolute DC index," VKSPE–SWPEA 2027.

The code simulates a two-level voltage-source inverter feeding a surface-mounted PMSM under field-oriented current control, with residual current-sensor offset, dead time and single-switch open-circuit faults. It then evaluates two families of detectors on the same windows:

- the normalized average current (NAC) with a fixed threshold, and its variants: a current gate, an amplitude-dependent threshold, per-torque thresholds and an error-budget threshold (B0, B1, B2, B5, B6);
- the absolute angle-synchronous DC index D: the largest per-phase average over whole electrical periods, in amperes, with a split-conformal threshold set on healthy nominal-load windows.

## Requirements

```
git clone https://github.com/TrinhQuocNguyen/VKSPE2027_Light-load_false_alarms.git
cd VKSPE2027_Light-load_false_alarms
pip install -r requirements.txt
```

Python 3 with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`). The results in the paper were produced with Python 3.14, NumPy 2.4, SciPy 1.18 and Matplotlib 3.11. All simulations run on the CPU.

## Quick check

```
python tests/test_metrics.py
```

This checks the Wilson intervals, the split-conformal threshold, the scores on synthetic currents with known answers, the detector rules and a short simulation of healthy and faulty drives. It takes about a minute.

## Reproducing the results

1. **Simulations** (about 1–2 hours of total job time; outputs about 40 MB):
   ```
   scripts/run_jobs.sh 4          # 4 parallel jobs; outputs go to runs/ (or to $VSI_RUNS)
   ```
   `scripts/jobs_main.txt` lists the main experiments and `scripts/jobs_supp.txt` the supplementary ones. Every random draw is seeded from the experiment, offset, dead time and data split (`seed_for` in `src/experiments.py`), so the runs are deterministic.

2. **Evaluation and analyses** (minutes; results are written to `results/`):
   ```
   python analysis/evaluate_main.py   # E1, E3, E4, E5 -> results/results_main.json
   python analysis/evaluate_supp.py   # S1, S2         -> results/results_supp.json
   python analysis/analysis.py        #                -> results/analysis_results.json
   python analysis/zero_sequence.py   #                -> results/zero_sequence.json
   python analysis/posthoc.py         #                -> results/posthoc.json
   ```
   `results/` already contains the outputs used in the paper, so step 2 and the figures can be checked against them.

3. **Figures** (written to `figures/output/`):
   ```
   cd figures
   python fig1_mechanism.py
   python fig2_per_torque.py
   python fig3_time_traces.py   # needs the raw runs of step 1
   ```

## Experiments

| Label | What it varies | Runner |
|---|---|---|
| E1 | residual offset r = 0, 0.1, 0.25, 0.5, 0.75, 1 % of rated current, dead time 2.5 µs (k = 1) | `experiments.py grid` |
| E3 | dead time k = 0, 1, 2 (× 2.5 µs) × offset r = 0, 0.5, 1 % | `experiments.py grid` |
| E4 | sliding windows around fault onset and healthy torque steps, r = 0.5 and 1 % | `experiments.py delay` |
| E5 | 48 units with fixed sensor offsets and plant parameters, with and without offset drift | `experiments.py units` |
| S1 | three more calibration-and-test replicates of r = 1 %, k = 1 | `experiments_supp.py rep` |
| S2 | zero-offset ablation of the simulator imperfections and of the integration step | `experiments_supp.py ablate` |

Each grid cell has 1920 healthy calibration windows at 1–4 N·m (`calA`), 768 more at 0.5 and 0.75 N·m (`calB`, used only by B5 and D-B), and a test grid of 8 speeds × 10 torques with 24 healthy and 24 faulty windows per point. Light load is 0.2–0.75 N·m and nominal load 1–4 N·m.

## Layout

```
src/         simulator (sim_vsi.py), scores (scores.py), detector rules and metrics (metrics.py),
             experiment runners (experiments.py, experiments_supp.py)
scripts/     job lists and the job runner
analysis/    evaluation and analysis scripts (paths.py sets the input and output folders)
figures/     figure scripts
results/     summary JSON files used in the paper
tests/       checks of the metrics, scores and simulator
```

## Where the numbers in the paper come from

| Paper | Source |
|---|---|
| Table 2, light-load rates per detector and offset | `results_main.json` → `E1.<r>.alpha0.01.strata.<detector>.light` |
| Dead-time results (Section 3.3) | `results_main.json` → `E3.<r>_dt<k>` and `E1.<r>` |
| Replicates at r = 1 % (Section 3.2) | `results_supp.json` → `S1` |
| Zero-offset ablation (Section 3.1) | `results_supp.json` → `S2` |
| Operating envelope, delay, blanking, error-budget sweep, units | `analysis_results.json` → `A7`, `A8`/`A11`, `A3`, `A9`, `A10` |
| Table 3, detection at matched false-alarm rates | `analysis_results.json` → `A9.*.matched_FPR_TPR` (B0, B2, B6, D); `posthoc.json` → `matched_FPR_TPR.D0` |
| Zero-sequence decomposition and D0 (Section 3.2) | `zero_sequence.json` |
| Synchronous-window B0, offset estimate from calibration data | `posthoc.json` |

Rates are given in percent as `[point estimate, Wilson 95 % lower bound, upper bound]`.

## Limitations

All results come from one simulated drive with ideal switches and three current sensors. The integration step (one fortieth of the PWM period) also sets the switching-edge resolution, which equals one dead-time step; see the paper for what this implies.

## License

MIT; see `LICENSE`.
