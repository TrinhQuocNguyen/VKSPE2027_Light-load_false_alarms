"""Supplementary experiments S1 and S2. Uses experiments.py, sim_vsi.py and scores.py unchanged.

  python experiments_supp.py rep    --rep N --part calA|calB|test --out DIR
  python experiments_supp.py ablate --cond C --dt K --out DIR

S1 (rep): the E1 cell r = 1 %, k = 1 with fresh seeds for calibration and test (replicate N = 1..3).
    Rows, sizes and every rule are those of `experiments.py grid`; only the seeds change.
    Seed = seed_for(part, 1.0, 1) + 20_000_000 + 1_000_000 * N  (disjoint from every main-experiment seed).
S2 (ablate): the r = 0 test grid of E1/E3 (same rows, same seeds as the main runs), with imperfections
    switched off per condition. Scores are computed on the measured currents (as in E1) and on the
    true plant currents, to separate sensor-side from plant-side DC.
    Conditions: base (main settings), noise0, gain0, rl0 (R, L at nominal), settle (0.10 s instead of
    0.03 s before the window), all0 (all four), all0_sub80 (all0 with half the integration step,
    dead-time steps doubled so the dead time stays k x 2.5 us).
    Random draws stay unconditional (noise and gain draws are scaled by zero, R/L draws are made
    and discarded), so the random streams of all conditions are identical.
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as X  # noqa: E402  (constants, seed_for, sim_batch, save)
from scores import scores  # noqa: E402
from sim_vsi import simulate  # noqa: E402

REP_BASE, REP_STEP = 20_000_000, 1_000_000
CONDS = {
    "base": dict(noise=0.005, gain=0.005, rl=True, settle=X.SETTLE, sub=40),
    "noise0": dict(noise=0.0, gain=0.005, rl=True, settle=X.SETTLE, sub=40),
    "gain0": dict(noise=0.005, gain=0.0, rl=True, settle=X.SETTLE, sub=40),
    "rl0": dict(noise=0.005, gain=0.005, rl=False, settle=X.SETTLE, sub=40),
    "settle": dict(noise=0.005, gain=0.005, rl=True, settle=0.10, sub=40),
    "all0": dict(noise=0.0, gain=0.0, rl=False, settle=0.10, sub=40),
    "all0_sub80": dict(noise=0.0, gain=0.0, rl=False, settle=0.10, sub=80),
}


def rep_seed(part, n):
    assert n >= 1
    return X.seed_for(part, 1.0, 1) + REP_BASE + REP_STEP * n


def test_rows(seed7):
    frng = np.random.default_rng(seed7)
    rows = []
    for s, t in itertools.product(X.SPEEDS, X.TORQUES):
        rows += [(s, t, 0)] * X.N_H
        rows += [(s, t, int(f)) for f in frng.integers(1, 7, X.N_F)]
    return np.array(rows, float)


def cmd_rep(a):
    if a.part == "calA":
        meta = np.array([(s, t, 0) for s, t in itertools.product(X.CAL_SPEEDS, X.CAL_TORQUES_A) for _ in range(X.N_CAL)], float)
    elif a.part == "calB":
        meta = np.array([(s, t, 0) for s, t in itertools.product(X.CAL_SPEEDS, X.CAL_TORQUES_B) for _ in range(X.N_CAL)], float)
    else:
        meta = test_rows(rep_seed("test", a.rep) + 7)
    sc = X.sim_batch(meta, rep_seed(a.part, a.rep), 0.01, 1)
    X.save(a.out, f"grid_{a.part}_off1_dt1", meta, sc, rep=a.rep, seed=rep_seed(a.part, a.rep))


def cmd_ablate(a, chunk=2400):
    c = CONDS[a.cond]
    seed = X.seed_for("test", 0.0, a.dt)
    meta = test_rows(seed + 7)
    n0 = int(round(c["settle"] * X.FSW))
    t_total = c["settle"] + X.WIN / X.FSW
    dts = a.dt * c["sub"] // 40
    res = []
    for s in range(0, len(meta), chunk):  # mirrors experiments.sim_batch (same rng calls, same order)
        m = meta[s:s + chunk]
        B = len(m)
        rng = np.random.default_rng(seed * 1000 + s)
        R = rng.uniform(0.8, 1.2, B)
        L = rng.uniform(0.9, 1.1, B)
        if not c["rl"]:
            R, L = np.ones(B), np.ones(B)
        o = simulate(m[:, 0], m[:, 1], m[:, 2].astype(int), t_total=t_total, seed=seed * 1000 + s + 1,
                     R_scale=R, L_scale=L, offset=0.0, deadtime_steps=dts, noise=c["noise"],
                     gain_err=c["gain"], params={"sub": c["sub"]})
        sm = scores(o["i_meas"][:, :, n0:n0 + X.WIN], o["theta"][:, n0:n0 + X.WIN])
        stt = scores(o["i_true"][:, :, n0:n0 + X.WIN], o["theta"][:, n0:n0 + X.WIN])
        res.append(dict(sm, C0_true=stt["C0"], A_true=stt["A"], NAC_true=stt["NAC"]))
    sc = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    X.save(a.out, f"ablate_{a.cond}_off0_dt{a.dt}", meta, sc, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rep", "ablate"])
    ap.add_argument("--rep", type=int)
    ap.add_argument("--part", choices=["calA", "calB", "test"])
    ap.add_argument("--cond", choices=list(CONDS))
    ap.add_argument("--dt", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tic = time.time()
    {"rep": cmd_rep, "ablate": cmd_ablate}[a.cmd](a)
    print(f"{a.cmd} {vars(a)} done in {time.time() - tic:.0f}s", flush=True)


if __name__ == "__main__":
    main()
