"""Performance metrics (plan section 2.4 / 10). Every number is computed against the Isaac Lab reference
driven by the SAME logged command r (50 Hz hold), axis by axis.

  gap_rms / gap_max     |q - q_isaac_nominal|                       sim-to-real gap
  envelope_in           share of samples inside the training-distribution band
  err_rms               |q - r|
  ss_err                mean |q - r| over the last 0.5 s of every step plateau
  rise / overshoot      10-90 % rise time and overshoot per step
  tau_rms / tau_max / sat_ratio
  osc                   residual oscillation: RMS of q high-passed above 8 Hz
  recovery              time to come back within 0.2 deg of the pre-disturbance level after a disturbance pulse
  coupling              max deviation of the other axis while it is commanded to hold
  foot_err              virtual plant only: |q_foot - q_encoder| (what backlash hides from the encoders)
"""
from __future__ import annotations

import numpy as np
import scipy.signal as ss

from . import reference as ref

_ENV_CACHE = {}


def _isaac(t, r, axis, q0, envelope):
    tn, qn, _, _ = ref.nominal(t, r, axis, q0)
    out = dict(nominal=np.interp(t, tn, qn))
    if envelope:
        key = (axis, round(float(q0), 3), len(t), round(float(np.sum(r)), 6), round(float(np.sum(r * np.arange(len(r)))), 3))
        if key not in _ENV_CACHE:
            te, lo, hi, _ = ref.envelope(t, r, axis, q0, samples=envelope if isinstance(envelope, int) and envelope > 1 else None)
            _ENV_CACHE[key] = (np.interp(t, te, lo), np.interp(t, te, hi))
        out["lo"], out["hi"] = _ENV_CACHE[key]
    return out


def steps(t, r, min_jump=np.radians(1.0)):
    d = np.diff(r)
    idx = np.where(np.abs(d) > min_jump)[0] + 1
    ends = list(idx[1:]) + [len(r)]
    return [(i, e) for i, e in zip(idx, ends) if t[e - 1] - t[i] > 0.6]


def axis_metrics(L, axis, envelope=False, t_min=1.0):
    t = L["t"][:, 0]
    q, r = L["q"][:, axis], L["r"][:, axis]
    Ts = float(np.median(np.diff(t)))
    m = t >= t_min
    I = _isaac(t, r, axis, q[0], envelope)
    gap = q - I["nominal"]
    out = dict(gap_rms=_deg_rms(gap[m]), gap_max=float(np.degrees(np.abs(gap[m]).max())),
               err_rms=_deg_rms((q - r)[m]))
    if envelope:
        inside = (q >= I["lo"] - 1e-4) & (q <= I["hi"] + 1e-4)
        out["envelope_in"] = float(inside[m].mean())
    st = steps(t, r)
    if st:
        ss_e, rise, ovs = [], [], []
        for i, e in st:
            n_end = min(max(1, int(0.5 / Ts)), e - i)
            if n_end > 0:
                ss_e.append(np.degrees(np.abs(q[e - n_end:e] - r[e - n_end:e]).mean()))
            q_start, q_goal = q[i - 1], r[i]
            amp = q_goal - q_start
            if abs(amp) < 1e-6:
                continue
            y = (q[i:e] - q_start) / amp
            try:
                t10 = t[i + np.where(y >= 0.1)[0][0]]
                t90 = t[i + np.where(y >= 0.9)[0][0]]
                rise.append(t90 - t10)
            except IndexError:
                rise.append(np.nan)
            ovs.append(max(0.0, float(y.max() - 1.0)) * 100)
        out.update(ss_err=float(np.mean(ss_e)) if ss_e else np.nan, rise=float(np.nanmean(rise)) if rise else np.nan,
                   overshoot=float(np.mean(ovs)) if ovs else np.nan)
    tau = L["tau_j"][m, axis]
    out.update(tau_rms=float(np.sqrt(np.mean(tau ** 2))), tau_max=float(np.abs(tau).max()))
    if "tau_m" in L:
        cap = 0.3 * 90.0
        out["sat_ratio"] = float((np.abs(L["tau_m"][m]) >= 0.999 * cap).any(1).mean())
    b, a = ss.butter(2, 8.0, "high", fs=1 / Ts)
    out["osc"] = _deg_rms(ss.filtfilt(b, a, q)[m]) if m.sum() > 30 else np.nan
    dist = L["dist"][:, axis] if "dist" in L else np.zeros_like(q)
    if np.any(dist != 0):
        i0 = np.where(dist != 0)[0][0]
        i1 = np.where(dist != 0)[0][-1] + 1
        base = np.mean(q[max(0, i0 - int(0.3 / Ts)):i0])
        dev = np.abs(q[i1:] - base)
        out["dist_peak"] = float(np.degrees(np.abs(q[i0:] - base).max()))
        back = np.where(np.degrees(dev) < 0.2)[0]
        out["recovery"] = float(back[0] * Ts) if len(back) else np.nan
    other = 1 - axis
    out["coupling"] = float(np.degrees(np.abs(L["q"][m, other] - L["r"][m, other]).max()))
    if "q_foot" in L and np.isfinite(L["q_foot"][:, axis]).any():
        out["foot_err_max"] = float(np.degrees(np.nanmax(np.abs(L["q_foot"][m, axis] - q[m]))))
        out["foot_gap_rms"] = _deg_rms((L["q_foot"][m, axis] - I["nominal"][m]))
    return out


def _deg_rms(x):
    return float(np.degrees(np.sqrt(np.mean(np.asarray(x) ** 2)))) if len(x) else np.nan


def estimation_metrics(L, axis, t_min=1.0):
    """State-estimation accuracy (course item 5).
    Virtual plant: vs the true foot / motor state.  Robot: innovation whiteness and a non-causal
    smoothed derivative as velocity reference (no foot sensor)."""
    t = L["t"][:, 0]
    m = t >= t_min
    xh = L["x_hat"][:, 3 * axis:3 * axis + 3]
    q, qd = L["q"][:, axis], L["qd"][:, axis]
    out = {}
    if not np.isfinite(xh[:, 0]).any():
        return out
    Ts = float(np.median(np.diff(t)))
    b, a = ss.butter(2, 20.0, fs=1 / Ts)
    v_ref = ss.filtfilt(b, a, np.gradient(q, Ts))
    out["vel_err_rms"] = float(np.sqrt(np.mean((xh[m, 1] - v_ref[m]) ** 2)))
    out["pos_resid_rms_deg"] = _deg_rms(xh[m, 0] - q[m])
    innov = q[m] - xh[m, 0]
    innov = innov - innov.mean()
    if len(innov) > 100:
        ac = np.correlate(innov, innov, "full")[len(innov) - 1:len(innov) + 50]
        out["innov_acf_lag1"] = float(ac[1] / ac[0]) if ac[0] > 0 else np.nan
    if "q_foot" in L and np.isfinite(L["q_foot"][:, axis]).any():
        out["foot_vs_estimate_rms_deg"] = _deg_rms(L["q_foot"][m, axis] - xh[m, 0])
    return out
