"""System identification of the joint-space ankle axis (course item 2, plan section 4).

Data: closed-loop runs (weak PD + excitation torque e on the test axis).  u = commanded joint torque tau_j
(= PD output + e), y = q (encoder FK).  Because u is correlated with the noise through the feedback, the
frequency response uses e as instrument:   G(jw) = S_ye(w) / S_ue(w)   (indirect / IV estimate).

Models (input = joint torque, output = joint angle):
  M1  1 / (J s^2 + B s + k)
  M2  exp(-s tau) / (J s^2 + B s + k)
  M3  M2 + Coulomb friction Fc tanh(qd / 0.01)           (time domain only, nonlinear)
Fitting: frequency domain (log-magnitude + phase, coherence-weighted), then time domain on short segments
(k-step simulation re-initialised from the measured state, so the marginally stable plant does not drift).
"""
from __future__ import annotations

import json

import numpy as np
import scipy.optimize as so
import scipy.signal as ss


def load_log(path):
    d = np.load(path, allow_pickle=True)
    L = {k: d[k] for k in d.files}
    L["meta"] = json.loads(str(L["meta"]))
    return L


def nrmse_fit(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(100.0 * (1.0 - np.linalg.norm(y - yhat) / max(np.linalg.norm(y - y.mean()), 1e-12)))


# ------------------------------------------------------------------ frequency domain
def frf(L, axis, nperseg_s=8.0, band=(1.0, 20.0), t_min=1.0):
    t = L["t"][:, 0]
    Ts = float(np.median(np.diff(t)))
    m = t >= t_min
    y, u, e = L["q"][m, axis], L["tau_j"][m, axis], L["exc"][m, axis]
    nps = int(nperseg_s / Ts)
    f, Sye = ss.csd(y, e, fs=1 / Ts, nperseg=nps, detrend="linear")
    _, Sue = ss.csd(u, e, fs=1 / Ts, nperseg=nps, detrend="linear")
    _, coh = ss.coherence(y, e, fs=1 / Ts, nperseg=nps, detrend="linear")
    sel = (f >= band[0]) & (f <= band[1])
    return f[sel], (Sye / Sue)[sel], coh[sel]


def model_frf(p, f, delay=True):
    s = 2j * np.pi * f
    G = 1.0 / (p["J"] * s ** 2 + p["B"] * s + p["k"])
    return G * np.exp(-s * p.get("tau", 0.0)) if delay else G


def fit_frf(f, G, coh, init, delay=True):
    w = np.sqrt(np.clip(coh, 0.05, 1.0))
    names = ["J", "B", "k"] + (["tau"] if delay else [])
    x0 = np.array([init[n] for n in names], float)
    lo = np.array([0.01, 0.0, 0.0] + ([0.0] if delay else []))
    hi = np.array([1.0, 20.0, 5.0] + ([0.015] if delay else []))
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def res(x):
        p = dict(zip(names, x))
        Gm = model_frf(p, f, delay)
        r = np.log(Gm / G)                      # complex log: magnitude (real) and phase (imag)
        ph = np.angle(np.exp(1j * r.imag))
        return np.concatenate([w * r.real, w * ph])

    sol = so.least_squares(res, x0, bounds=(lo, hi), x_scale="jac")
    p = dict(zip(names, sol.x))
    ci = _ci(sol)
    return p, dict(zip(names, ci)), float(np.sum(sol.fun ** 2)), len(sol.fun)


def _ci(sol):
    J = sol.jac
    dof = max(len(sol.fun) - len(sol.x), 1)
    s2 = float(np.sum(sol.fun ** 2) / dof)
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        return 1.96 * np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(len(sol.x), np.nan)


# ------------------------------------------------------------------ time domain (segment simulation)
def segments(L, axis, seg_s=0.5, t_min=1.0, max_segments=60):
    t = L["t"][:, 0]
    Ts = float(np.median(np.diff(t)))
    n = int(seg_s / Ts)
    idx = np.where(t >= t_min)[0]
    starts = idx[:: n][:-1]
    if len(starts) > max_segments:
        starts = starts[np.linspace(0, len(starts) - 1, max_segments).astype(int)]
    return Ts, n, starts


def simulate_segments(p, L, axis, seg_s=0.5, t_min=1.0, coulomb=False, sub=4):
    """k-step prediction: every segment starts from the measured (q, qd) and is driven by the logged u."""
    Ts, n, st = segments(L, axis, seg_s, t_min)
    u_all, q_all, qd_all = L["tau_j"][:, axis], L["q"][:, axis], L["qd"][:, axis]
    tau = p.get("tau", 0.0)
    d_int, d_frac = int(np.floor(tau / Ts)), (tau / Ts) - np.floor(tau / Ts)
    K = len(st)
    q, v = q_all[st].copy(), qd_all[st].copy()
    Y = np.zeros((K, n))
    h = Ts / sub
    for j in range(n):
        i = st + j - d_int
        u0 = u_all[np.clip(i, 0, len(u_all) - 1)]
        u1 = u_all[np.clip(i - 1, 0, len(u_all) - 1)]
        u = (1 - d_frac) * u0 + d_frac * u1
        for _ in range(sub):
            f = p["k"] * q + (p.get("Fc", 0.0) * np.tanh(v / 0.01) if coulomb else 0.0)
            v = (v + h * (u - f) / p["J"]) / (1.0 + h * p["B"] / p["J"])     # damping implicit
            q = q + h * v
        Y[:, j] = q
    meas = np.stack([q_all[s + 1:s + 1 + n] for s in st])
    return Y, meas


def fit_time(L, axis, init, coulomb=False, delay=True, seg_s=0.5):
    names = ["J", "B", "k"] + (["tau"] if delay else []) + (["Fc"] if coulomb else [])
    x0 = np.array([init.get(n, 0.5 if n == "Fc" else 0.0) for n in names], float)
    lo = np.array([0.01, 0.0, 0.0] + ([0.0] if delay else []) + ([0.0] if coulomb else []))
    hi = np.array([1.0, 20.0, 5.0] + ([0.015] if delay else []) + ([5.0] if coulomb else []))
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def res(x):
        Y, M = simulate_segments(dict(zip(names, x)), L, axis, seg_s, coulomb=coulomb)
        r = (Y - M).ravel()
        return np.where(np.isfinite(r), r, 1.0)

    sol = so.least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=60)
    p = dict(zip(names, sol.x))
    return p, dict(zip(names, _ci(sol))), sol


def validate(p, L, axis, coulomb=False, seg_s=0.5):
    Y, M = simulate_segments(p, L, axis, seg_s, coulomb=coulomb)
    return nrmse_fit(M.ravel(), Y.ravel()), Y, M


def aic(sse, n, k):
    return float(n * np.log(max(sse, 1e-300) / n) + 2 * k)


def identify(L_est, L_val, axis, init):
    """Full procedure for one axis: FRF -> M1/M2 frequency fits -> M2/M3 time refinement -> validation table."""
    f, G, coh = frf(L_est, axis)
    out = dict(frf=dict(f=f.tolist(), mag=np.abs(G).tolist(), phase=np.angle(G).tolist(), coh=coh.tolist()), models={})
    p1, c1, sse1, n1 = fit_frf(f, G, coh, init, delay=False)
    p2, c2, sse2, n2 = fit_frf(f, G, coh, dict(init, **p1, tau=init.get("tau", 0.004)), delay=True)
    p2t, c2t, sol2 = fit_time(L_est, axis, p2, coulomb=False)
    p3t, c3t, sol3 = fit_time(L_est, axis, dict(p2, Fc=init.get("Fc", 1.0)), coulomb=True)
    rows = [("M1 freq", p1, c1, False, aic(sse1, n1, 3)), ("M2 freq", p2, c2, False, aic(sse2, n2, 4)),
            ("M2 time", p2t, c2t, False, aic(float(np.sum(sol2.fun ** 2)), len(sol2.fun), 4)),
            ("M3 time", p3t, c3t, True, aic(float(np.sum(sol3.fun ** 2)), len(sol3.fun), 5))]
    for name, p, c, coul, a in rows:
        fe, _, _ = validate(p, L_est, axis, coulomb=coul)
        fv, _, _ = validate(p, L_val, axis, coulomb=coul) if L_val is not None else (np.nan, None, None)
        out["models"][name] = dict(params={k: float(v) for k, v in p.items()}, ci95={k: float(v) for k, v in c.items()},
                                   fit_est=fe, fit_val=fv, aic=a)
    return out


# ------------------------------------------------------------------ friction (constant-velocity passes)
def friction_passes(L, axis, v_min=0.05, v_max=1.5, n_bins=12):
    """F = (tau_plus - tau_minus) / 2 per position bin: gravity, inertia and position terms cancel."""
    q, qd, tau = L["q"][:, axis], L["qd"][:, axis], L["tau_j"][:, axis]
    m = (np.abs(qd) > v_min) & (np.abs(qd) < v_max)
    q, qd, tau = q[m], qd[m], tau[m]
    edges = np.linspace(np.percentile(q, 5), np.percentile(q, 95), n_bins + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (q >= a) & (q < b)
        tp, tm = tau[sel & (qd > 0)], tau[sel & (qd < 0)]
        vp, vm = qd[sel & (qd > 0)], qd[sel & (qd < 0)]
        if len(tp) > 5 and len(tm) > 5:
            rows.append(((a + b) / 2, (tp.mean() - tm.mean()) / 2, (vp.mean() - vm.mean()) / 2))
    rows = np.array(rows)
    F = rows[:, 1]
    return dict(coulomb_plus_viscous=float(np.median(F)), per_bin=rows.tolist(), mean_speed=float(np.median(rows[:, 2])))


def friction_fit(results):
    """results: list of (speed, F) over several speeds -> Coulomb + viscous by linear regression."""
    v = np.array([r[0] for r in results]); F = np.array([r[1] for r in results])
    A = np.vstack([np.ones_like(v), v]).T
    (Fc, Fv), *_ = np.linalg.lstsq(A, F, rcond=None)
    return dict(coulomb=float(Fc), viscous=float(Fv))
