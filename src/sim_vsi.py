"""Batched simulation of a two-level voltage-source inverter (VSI) driving a
surface-mounted PMSM under field-oriented current control, with optional
single-switch open-circuit faults.

Model
-----
* Speed is imposed (dynamometer test bench), so the mechanical equation is not
  integrated; the operating point is (electrical speed, torque command).
* PMSM in the stationary abc frame with a balanced, isolated neutral:
      L di/dt = v_phase - R i - e,   e = -w_e psi_f [sin th, sin(th-2pi/3), sin(th+2pi/3)]
  (L = Ld = Lq, surface-mounted machine).
* Inverter: regular-sampled carrier comparison with min-max zero-sequence
  injection (equivalent to SVPWM), triangular carrier at f_sw. Optional dead
  time of `deadtime_steps` integration steps (2.5 us each with the defaults):
  during dead time the pole voltage follows the sign of the phase current.
* Open-circuit fault of a switch: its gate signal is ignored; the leg current
  then flows through the antiparallel diodes. For leg x with pole voltage
  v_xN (relative to the negative DC rail):
      healthy:      v_xN = Vdc * s_x
      upper open:   v_xN = 0 if i_x > 0 else Vdc * s_x
      lower open:   v_xN = Vdc if i_x < 0 else Vdc * s_x
  The phase voltage is v_xn = v_xN - mean(v_aN, v_bN, v_cN).
* Control: synchronous PI current control in dq with cross-coupling
  decoupling, executed once per PWM period (single update), id* = 0,
  iq* = T* / (1.5 p psi_f). Phase currents are sampled at the carrier peak,
  once per PWM period, with sensor gain error, offset and white noise.

Per-unit sensor parameters can be passed in (s_off, s_gain, (B, 3) arrays), and an optional
torque step (torque_step = (B, 2) array of [t_step, torque_after]).
Everything is vectorised over a batch of independent runs (numpy).
Fault codes: 0 healthy, 1..6 = switches S1..S6 with S1/S2 = upper/lower of
leg a, S3/S4 leg b, S5/S6 leg c.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
SHIFT = np.array([0.0, -TWO_PI / 3.0, TWO_PI / 3.0])

DEFAULT = dict(
    Vdc=300.0,      # V
    R=0.5,          # ohm
    L=2.0e-3,       # H
    psi=0.1,        # Wb (PM flux linkage)
    p=4,            # pole pairs
    fsw=10e3,       # Hz
    sub=40,         # integration steps per PWM period
    I_rated=10.0,   # A (peak), used for noise scaling
)


def simulate(speed_rpm, torque, fault, t_total, t_fault=None, seed=0,
             R_scale=None, L_scale=None, noise=0.005, offset=0.005,
             gain_err=0.005, intermittent=None, params=None, deadtime_steps=0,
             s_off=None, s_gain=None, torque_step=None):
    """Simulate a batch of runs.

    speed_rpm, torque, fault: arrays of shape (B,).
    t_total: simulated time in s. t_fault: time when the fault starts (array
    (B,) or None = from t=0). intermittent: None or (B, 2) array of
    [t_on, t_off] for a fault active only inside that interval.
    Returns dict with sampled currents i_meas (B, 3, N), true currents
    i_true (B, 3, N), electrical angle theta (B, N) and t (N,), sampled at fsw.
    """
    P = dict(DEFAULT)
    if params:
        P.update(params)
    rng = np.random.default_rng(seed)
    speed_rpm = np.asarray(speed_rpm, float)
    torque = np.asarray(torque, float)
    fault = np.asarray(fault, int)
    B = speed_rpm.shape[0]
    R = P["R"] * (np.ones(B) if R_scale is None else np.asarray(R_scale, float))
    L = P["L"] * (np.ones(B) if L_scale is None else np.asarray(L_scale, float))
    Vdc, psi, p, fsw, sub = P["Vdc"], P["psi"], P["p"], P["fsw"], P["sub"]
    # the controller uses the nominal parameters (it does not know the drift)
    Rn, Ln = P["R"], P["L"]

    we = speed_rpm / 60.0 * TWO_PI * p                    # electrical rad/s
    th0 = rng.uniform(0, TWO_PI, B)
    iq_ref0 = torque / (1.5 * p * psi)
    if torque_step is not None:
        torque_step = np.asarray(torque_step, float)
        iq_ref1 = torque_step[:, 1] / (1.5 * p * psi)
    wc = TWO_PI * 500.0                                   # current-loop bandwidth
    Kp, Ki = Ln * wc, Rn * wc

    Ts = 1.0 / fsw
    dt = Ts / sub
    n_per = int(round(t_total * fsw))
    if t_fault is None:
        t_fault = np.zeros(B)
    t_fault = np.asarray(t_fault, float)

    # sensor imperfections, fixed per run
    # per-unit sensor parameters can be passed in as (B, 3) arrays
    g_draw = 1.0 + gain_err * rng.standard_normal((B, 3))
    o_draw = offset * P["I_rated"] * rng.standard_normal((B, 3))
    s_gain = g_draw if s_gain is None else np.asarray(s_gain, float)
    s_off = o_draw if s_off is None else np.asarray(s_off, float)

    i = np.zeros((B, 3))
    xi_d = np.zeros(B)
    xi_q = np.zeros(B)
    leg = np.where(fault > 0, (fault - 1) // 2, -1)        # 0,1,2 or -1
    upper = (fault > 0) & ((fault - 1) % 2 == 0)
    lower = (fault > 0) & ((fault - 1) % 2 == 1)
    legmask = np.zeros((B, 3), bool)
    legmask[np.arange(B)[fault > 0], leg[fault > 0]] = True

    out_meas = np.zeros((B, 3, n_per), np.float32)
    out_true = np.zeros((B, 3, n_per), np.float32)
    out_th = np.zeros((B, n_per), np.float32)
    carrier_phase = (np.arange(sub) + 0.5) / sub           # in [0,1)
    carrier = np.abs(2.0 * carrier_phase - 1.0)            # triangle 1 -> 0 -> 1 over one period
    s_prev = np.zeros((B, 3))
    dt_left = np.zeros((B, 3), int)

    for k in range(n_per):
        t0 = k * Ts
        th = th0 + we * t0
        # --- sample currents (carrier peak = start of period) ---
        meas = s_gain * i + s_off + noise * P["I_rated"] * rng.standard_normal((B, 3))
        out_meas[:, :, k] = meas
        out_true[:, :, k] = i
        out_th[:, k] = np.mod(th, TWO_PI)
        # --- controller (uses measured currents) ---
        ca, cb, cc = np.cos(th + SHIFT[0]), np.cos(th + SHIFT[1]), np.cos(th + SHIFT[2])
        sa, sb, sc = np.sin(th + SHIFT[0]), np.sin(th + SHIFT[1]), np.sin(th + SHIFT[2])
        id_m = (2.0 / 3.0) * (meas[:, 0] * ca + meas[:, 1] * cb + meas[:, 2] * cc)
        iq_m = -(2.0 / 3.0) * (meas[:, 0] * sa + meas[:, 1] * sb + meas[:, 2] * sc)
        iq_ref = iq_ref0 if torque_step is None else np.where(t0 >= torque_step[:, 0], iq_ref1, iq_ref0)
        ed, eq = -id_m, iq_ref - iq_m
        xi_d += Ki * ed * Ts
        xi_q += Ki * eq * Ts
        vd = Kp * ed + xi_d - we * Ln * iq_m
        vq = Kp * eq + xi_q + we * (Ln * id_m + psi)
        # voltage limit (linear SVPWM range) with anti-windup by clamping
        vmax = Vdc / np.sqrt(3.0)
        mag = np.sqrt(vd ** 2 + vq ** 2)
        sc_ = np.minimum(1.0, vmax / np.maximum(mag, 1e-9))
        vd, vq = vd * sc_, vq * sc_
        # inverse Park (use angle advanced by 1.5 Ts for the delay)
        tha = th + 1.5 * we * Ts
        va = vd * np.cos(tha + SHIFT[0]) - vq * np.sin(tha + SHIFT[0])
        vb = vd * np.cos(tha + SHIFT[1]) - vq * np.sin(tha + SHIFT[1])
        vc = vd * np.cos(tha + SHIFT[2]) - vq * np.sin(tha + SHIFT[2])
        vref = np.stack([va, vb, vc], 1)
        vref = vref - 0.5 * (vref.max(1, keepdims=True) + vref.min(1, keepdims=True))
        duty = np.clip(0.5 + vref / Vdc, 0.0, 1.0)         # (B,3)

        # --- plant integration over one PWM period ---
        for j in range(sub):
            t = t0 + j * dt
            s = (duty > carrier[j]).astype(float)          # gate commands
            vN = Vdc * s
            if deadtime_steps > 0:
                dt_left = np.where(s != s_prev, deadtime_steps, dt_left)
                in_dt = dt_left > 0
                vN = np.where(in_dt, np.where(i > 0, 0.0, Vdc), vN)
                dt_left = np.maximum(dt_left - 1, 0)
                s_prev = s
            active = (t >= t_fault)
            if intermittent is not None:
                active = active & (t >= intermittent[:, 0]) & (t < intermittent[:, 1])
            if np.any(active & (fault > 0)):
                ix = i[np.arange(B), np.maximum(leg, 0)]
                vx = vN[np.arange(B), np.maximum(leg, 0)]
                v_up = np.where(ix > 0, 0.0, vx)
                v_lo = np.where(ix < 0, Vdc, vx)
                vfault = np.where(upper, v_up, np.where(lower, v_lo, vx))
                use = active & (fault > 0)
                vN = np.where(legmask & use[:, None], vfault[:, None], vN)
            vph = vN - vN.mean(1, keepdims=True)
            the = th0 + we * t
            # back-EMF: e_x = d/dt [psi cos(th + shift_x)] = -w_e psi sin(th + shift_x)
            e = -we[:, None] * psi * np.sin(the[:, None] + SHIFT[None, :])
            di = (vph - R[:, None] * i - e) / L[:, None]
            i = i + di * dt
            i = i - i.mean(1, keepdims=True)               # isolated neutral
    t_axis = np.arange(n_per) * Ts
    return dict(i_meas=out_meas, i_true=out_true, theta=out_th, t=t_axis,
                speed_rpm=speed_rpm, torque=torque, fault=fault)


if __name__ == "__main__":
    import time
    B = 8
    tic = time.time()
    out = simulate(np.full(B, 1500.0), np.full(B, 2.0), np.array([0, 1, 2, 3, 4, 5, 6, 0]), 0.06, seed=1)
    print("sim time %.1fs" % (time.time() - tic))
    i = out["i_true"][:, :, -400:]
    print("peak currents per run:", np.round(np.abs(i).max((1, 2)), 2))
    print("mean currents per phase (healthy run 0):", np.round(i[0].mean(1), 3))
    print("mean currents per phase (fault S1 run 1):", np.round(i[1].mean(1), 3))
    print("mean currents per phase (fault S2 run 2):", np.round(i[2].mean(1), 3))
