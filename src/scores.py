"""Angle-synchronous scores over an integer number of electrical periods.

x: (B, 3, N) measured phase currents; th: (B, N) electrical angle in [0, 2pi).
For each window the largest K whole periods inside the window are used
(K >= 1). Per phase, c_h = mean(i_x * exp(-j h theta)) over those samples.
  A        = mean |i_alphabeta| over the same samples
  NAC_sync = max_x |c_0,x| / A
  EH2      = max_x 2|c_2,x| / A          (2nd harmonic, offset-free by construction)
  NAC      = max_x |mean i_x| / A_full over the full window (A_full = mean |i_alphabeta| over the window)
"""
import numpy as np


def scores(x, th):
    x = x.astype(np.float64)
    th = th.astype(np.float64)
    B, _, N = x.shape
    un = np.unwrap(th, axis=1)
    un = un - un[:, :1]
    K = np.maximum(np.floor(un[:, -1] / (2 * np.pi)).astype(int), 1)
    mask = un < (2 * np.pi * K)[:, None]
    w = mask / mask.sum(1, keepdims=True)
    al = x[:, 0]
    be = (x[:, 0] + 2 * x[:, 1]) / np.sqrt(3.0)
    amp = np.sqrt(al ** 2 + be ** 2)
    A = (amp * w).sum(1)
    out = {"A": A, "K": K}
    c0 = (x * w[:, None]).sum(2)
    out["C0"] = c0  # per-phase angle-synchronous DC (A)
    out["NAC_sync"] = np.abs(c0).max(1) / A
    for h in (1, 2, 3, 4):
        ch = (x * (w * np.exp(-1j * h * th))[:, None]).sum(2)
        out[f"H{h}"] = 2 * np.abs(ch) / A[:, None]
    out["EH2"] = out["H2"].max(1)
    Afull = amp.mean(1)
    out["NAC"] = np.abs(x.mean(2) / Afull[:, None]).max(1)
    out["A_full"] = Afull
    return out
