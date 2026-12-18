"""Experiment runner.

  python experiments.py grid  --offset_pct R --dt K --part calA|calB|test --out DIR
  python experiments.py units --offset_pct R --dt K --delta D --out DIR
  python experiments.py delay --offset_pct R --dt K --out DIR

grid  : calibration windows (calA: nominal load 1-4 N m; calB: 0.5 and 0.75 N m) or the test
        grid (8 speeds x 10 torques, 24 healthy + 24 faulty windows per point). Used for the
        offset sweep (E1, k = 1) and the dead-time x offset experiment (E3).
units : 48 simulated units with fixed sensors and plant parameters (E5).
delay : sliding windows around fault onset and healthy torque steps (E4).
--offset_pct is the residual sensor offset r (1 sigma, % of rated current), --dt the dead time
in integration steps (k x 2.5 us). Seeds are derived from (kind, offset, dead time, part).
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scores import scores  # noqa: E402
from sim_vsi import simulate  # noqa: E402

SPEEDS = [300, 600, 900, 1200, 1500, 1800, 2100, 2400]
TORQUES = [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4]
CAL_SPEEDS = [600, 1200, 1800, 2400]
CAL_TORQUES_A = [1, 1.5, 2, 3, 4]
CAL_TORQUES_B = [0.5, 0.75]
SETTLE, WIN, FSW, I_RATED = 0.03, 512, 10e3, 10.0
N_CAL, N_H, N_F, U = 96, 24, 24, 48
PARTS = {"calA": 1, "calB": 2, "test": 3, "units": 4, "delay": 5}


# The base formula gives the same seed to (r = 1%, k = 0) and (r = 0, k = 1), and to (r = 1%, k = 1)
# and (r = 0, k = 2). The cells (r = 1%, k = 0) and (r = 0, k = 2) are therefore moved to a disjoint range.
REASSIGNED = {(0, 100), (2, 0)}  # (dt, round(100 * offset_pct))


def seed_for(part, r, dt, delta=0.0):
    s = 10000 + 1000 * dt + 10 * int(round(r * 100)) + PARTS[part] + 100 * int(round(delta * 100))
    if (dt, int(round(r * 100))) in REASSIGNED:
        s += 10_000_000
    return s


def _assert_unique_seeds():
    keys = [(p, r, dt) for p in PARTS for r in (0, 0.1, 0.25, 0.5, 0.75, 1) for dt in (0, 1, 2)]
    seeds = [seed_for(*k) for k in keys]
    assert len(set(seeds)) == len(seeds), "seed collision"


_assert_unique_seeds()


def window_scores(i_meas, theta, n0=int(round(SETTLE * FSW))):
    sc = scores(i_meas[:, :, n0:n0 + WIN], theta[:, n0:n0 + WIN])
    return {k: v for k, v in sc.items()}


def sim_batch(meta, seed, offset, dt, s_off=None, s_gain=None, RL=None, t_total=SETTLE + WIN / FSW,
              t_fault=None, torque_step=None, chunk=2400, raw=False):
    """meta: (n, 3) [speed, torque, fault]. Returns per-window scores (or raw arrays)."""
    res = []
    for s in range(0, len(meta), chunk):
        m = meta[s:s + chunk]
        B = len(m)
        rng = np.random.default_rng(seed * 1000 + s)
        R = rng.uniform(0.8, 1.2, B) if RL is None else RL[0][s:s + chunk]
        L = rng.uniform(0.9, 1.1, B) if RL is None else RL[1][s:s + chunk]
        o = simulate(m[:, 0], m[:, 1], m[:, 2].astype(int), t_total=t_total, seed=seed * 1000 + s + 1,
                     R_scale=R, L_scale=L, offset=offset, deadtime_steps=dt,
                     s_off=None if s_off is None else s_off[s:s + chunk],
                     s_gain=None if s_gain is None else s_gain[s:s + chunk],
                     t_fault=None if t_fault is None else t_fault[s:s + chunk],
                     torque_step=None if torque_step is None else torque_step[s:s + chunk])
        res.append((o["i_meas"], o["theta"]) if raw else window_scores(o["i_meas"], o["theta"]))
    if raw:
        return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])
    return {k: np.concatenate([r[k] for r in res]) for k in res[0]}


def save(out, tag, meta, sc, **extra):
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, tag + ".npz"), meta=meta, speed=meta[:, 0], torque=meta[:, 1],
                        fault=meta[:, 2], **sc, **extra)


def cmd_grid(a):
    r = a.offset_pct / 100.0
    if a.part == "calA":
        rows = [(s, t, 0) for s, t in itertools.product(CAL_SPEEDS, CAL_TORQUES_A) for _ in range(N_CAL)]
    elif a.part == "calB":
        rows = [(s, t, 0) for s, t in itertools.product(CAL_SPEEDS, CAL_TORQUES_B) for _ in range(N_CAL)]
    else:
        frng = np.random.default_rng(seed_for("test", a.offset_pct, a.dt) + 7)
        rows = []
        for s, t in itertools.product(SPEEDS, TORQUES):
            rows += [(s, t, 0)] * N_H
            rows += [(s, t, int(f)) for f in frng.integers(1, 7, N_F)]
    meta = np.array(rows, float)
    sc = sim_batch(meta, seed_for(a.part, a.offset_pct, a.dt), r, a.dt)
    save(a.out, f"grid_{a.part}_off{a.offset_pct:g}_dt{a.dt}", meta, sc)


def cmd_units(a):
    """Per-unit design: each unit has fixed sensors and plant; calibration reps 1 and 2 at
    nominal points, then healthy and faulty test windows at all 80 points with drift delta."""
    r = a.offset_pct / 100.0
    base = seed_for("units", a.offset_pct, a.dt)  # delta left out on purpose: delta conditions are paired (same units)
    rng = np.random.default_rng(base)
    off = r * I_RATED * rng.standard_normal((U, 3))
    gain = 1 + 0.005 * rng.standard_normal((U, 3))
    Rs, Ls = rng.uniform(0.8, 1.2, U), rng.uniform(0.9, 1.1, U)
    drift = a.delta * r * I_RATED * np.random.default_rng(base + 1).standard_normal((U, 3))
    frng = np.random.default_rng(base + 2)
    cal = [(u, s, t, 0, rep) for u in range(U) for rep in (1, 2) for s, t in itertools.product(CAL_SPEEDS, CAL_TORQUES_A)]
    test = []
    for u in range(U):
        for s, t in itertools.product(SPEEDS, TORQUES):
            test += [(u, s, t, 0, 0), (u, s, t, int(frng.integers(1, 7)), 0)]
    for name, rows, dr in (("cal", cal, 0.0), ("test", test, 1.0)):
        rows = np.array(rows, float)
        uid = rows[:, 0].astype(int)
        sc = sim_batch(rows[:, 1:4], base + (11 if name == "cal" else 13), r, a.dt, s_off=off[uid] + dr * drift[uid],
                       s_gain=gain[uid], RL=(Rs[uid], Ls[uid]))
        save(a.out, f"units_{name}_off{a.offset_pct:g}_dt{a.dt}_d{a.delta:g}", rows[:, 1:4], sc, unit=uid,
             rep=rows[:, 4], unit_off=off, drift=drift)


def cmd_delay(a):
    """Fault onset at 0.15 s (faulty runs) and healthy torque steps at 0.15 s; sliding
    512-sample windows with a 10-sample hop; scores saved per window."""
    r = a.offset_pct / 100.0
    t_total, t_on, hop = 0.35, 0.15, 10
    rows, tf, ts = [], [], []
    for s, t in itertools.product([600, 1500, 2400], [0.2, 0.3, 0.5, 1, 3]):
        for f in range(1, 7):
            for _ in range(4):
                rows.append((s, t, f)); tf.append(t_on); ts.append((99.0, t))
    for s in [600, 1500, 2400]:
        for t0, t1 in ((0.2, 3.0), (3.0, 0.2)):
            for _ in range(16):
                rows.append((s, t0, 0)); tf.append(99.0); ts.append((t_on, t1))
    meta = np.array(rows, float)
    im, th = sim_batch(meta, seed_for("delay", a.offset_pct, a.dt), r, a.dt, t_total=t_total,
                       t_fault=np.array(tf), torque_step=np.array(ts), raw=True)
    n0 = int(round(SETTLE * FSW))
    starts = np.arange(n0, im.shape[2] - WIN + 1, hop)
    D = np.zeros((len(meta), len(starts)), np.float32)
    NAC = np.zeros_like(D)
    A = np.zeros_like(D)
    C0 = np.zeros((len(meta), len(starts), 3), np.float32)
    for j, st in enumerate(starts):
        sc = scores(im[:, :, st:st + WIN], th[:, st:st + WIN])
        D[:, j] = np.abs(sc["C0"]).max(1)
        NAC[:, j], A[:, j], C0[:, j] = sc["NAC"], sc["A_full"], sc["C0"]
    t_end = (starts + WIN) / FSW
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"delay_off{a.offset_pct:g}_dt{a.dt}.npz"), meta=meta,
                        t_fault=np.array(tf), torque_step=np.array(ts), t_end=t_end, D=D, NAC=NAC, A_full=A, C0=C0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "units", "delay"])
    ap.add_argument("--offset_pct", type=float, required=True)
    ap.add_argument("--dt", type=int, default=1)
    ap.add_argument("--part", choices=["calA", "calB", "test"])
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tic = time.time()
    {"grid": cmd_grid, "units": cmd_units, "delay": cmd_delay}[a.cmd](a)
    print(f"{a.cmd} {vars(a)} done in {time.time() - tic:.0f}s", flush=True)


if __name__ == "__main__":
    main()
