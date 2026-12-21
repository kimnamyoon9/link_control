"""Command and excitation signals. All return arrays on a given time grid.

Reference commands (q_des) are held at the policy rate (50 Hz) by the runner, as on the robot.
Spec strings used by scripts / matrix files:
  step:amp_deg=5,offset_deg=0,period=4          square steps around an offset
  chirp:amp_deg=5,f0=0.1,f1=5,T=30              log chirp
  hold:offset_deg=0
  ramp_tri:amp_deg=15,vel=0.3                   triangle (constant-velocity passes, friction)
  replay:path=data/policy_left_ankle.npz,column=pitch,scale=0.5   policy command replay (starts at 0)
Excitation torques for identification:
  sweep:amp=3,f0=0.1,f1=20,T=60   prbs:amp=3,order=10,div=4   multisine:amp=3,f0=0.1,f1=20,n=40
"""
from __future__ import annotations

import os

import numpy as np


def parse(spec):
    kind, _, rest = spec.partition(":")
    kw = {}
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        try:
            kw[k] = float(v)
        except ValueError:
            kw[k] = v
    return kind, kw


def duration(spec, default=30.0):
    kind, kw = parse(spec)
    if "T" in kw:
        return float(kw["T"])
    if kind == "step":
        return float(kw.get("period", 4.0)) * float(kw.get("cycles", 3))
    if kind == "ramp_tri":
        amp = np.radians(kw.get("amp_deg", 15.0))
        return 4 * amp / kw.get("vel", 0.3) * kw.get("cycles", 3)
    return default


def reference(spec, t):
    """q_des(t) [rad] for one axis."""
    kind, kw = parse(spec)
    off = np.radians(kw.get("offset_deg", 0.0))
    amp = np.radians(kw.get("amp_deg", 5.0))
    t0 = kw.get("start", 1.0)                       # quiet lead-in so every run starts at rest
    tt = np.clip(t - t0, 0.0, None)
    on = t >= t0
    if kind == "hold":
        return np.full_like(t, off)
    if kind == "step":
        P = kw.get("period", 4.0)
        ph = np.floor(tt / (P / 2)).astype(int) % 2
        return off + on * amp * np.where(ph == 0, 1.0, -1.0)
    if kind == "chirp":
        f0, f1, T = kw.get("f0", 0.1), kw.get("f1", 5.0), kw.get("T", 30.0) - t0
        k = (f1 / f0) ** (1.0 / T)
        phase = 2 * np.pi * f0 * (k ** np.minimum(tt, T) - 1) / np.log(k)
        win = np.clip(tt / 0.5, 0, 1) * np.clip((T - tt) / 0.5, 0, 1)
        return off + on * amp * np.sin(phase) * win
    if kind == "ramp_tri":
        v = kw.get("vel", 0.3)
        P = 4 * amp / v
        x = (tt % P) / P
        tri = np.where(x < 0.25, 4 * x, np.where(x < 0.75, 2 - 4 * x, 4 * x - 4))
        return off + on * amp * tri
    if kind == "replay":
        x = replay(kw["path"], np.clip(t - t0, 0.0, None), kw.get("column", "pitch"), 0.0)
        return off + on * kw.get("scale", 1.0) * x
    raise ValueError(f"unknown reference '{spec}'")


def replay(path, t, column, offset=0.0):
    """Policy ankle command from a log: npz with t + column, or CSV with t and the column."""
    path = os.path.expanduser(str(path))
    if not os.path.isabs(path):
        from . import ROOT
        path = os.path.join(ROOT, path)
    if path.endswith(".npz"):
        d = np.load(path)
        ts, x = d["t"], d[column]
    else:
        import csv
        with open(path) as f:
            rows = list(csv.DictReader(f))
        ts = np.array([float(r["t"]) for r in rows])
        x = np.array([float(r[column]) for r in rows])
    ts = ts - ts[0]
    return offset + np.interp(t, ts, x - x[0])


def excitation(spec, t, seed=0):
    """Identification torque [Nm]."""
    kind, kw = parse(spec)
    A = kw.get("amp", 3.0)
    t0 = kw.get("start", 1.0)
    tt = np.clip(t - t0, 0.0, None)
    on = (t >= t0).astype(float)
    if kind == "none":
        return np.zeros_like(t)
    if kind == "sweep":
        f0, f1, T = kw.get("f0", 0.1), kw.get("f1", 20.0), kw.get("T", 60.0) - t0
        k = (f1 / f0) ** (1.0 / T)
        ph = 2 * np.pi * f0 * (k ** np.minimum(tt, T) - 1) / np.log(k)
        return on * A * np.sin(ph) * np.clip(tt / 0.5, 0, 1) * np.clip((T - tt) / 0.5, 0, 1)
    if kind == "prbs":
        order, div = int(kw.get("order", 10)), int(kw.get("div", 4))
        dt = np.median(np.diff(t))
        seq = _prbs(order, len(t) // div + 2, seed)
        return on * A * np.repeat(seq, div)[: len(t)] * 1.0 + 0 * dt
    if kind == "multisine":
        f0, f1, n = kw.get("f0", 0.1), kw.get("f1", 20.0), int(kw.get("n", 40))
        fs = np.geomspace(f0, f1, n)
        rng = np.random.default_rng(seed)
        ph = rng.uniform(0, 2 * np.pi, n)
        x = np.sin(2 * np.pi * fs[None, :] * tt[:, None] + ph[None, :]).sum(1)
        return on * A * x / np.max(np.abs(x))
    raise ValueError(f"unknown excitation '{spec}'")


def _prbs(order, n, seed):
    taps = {7: (7, 6), 9: (9, 5), 10: (10, 7), 11: (11, 9), 15: (15, 14)}[order]
    state = (seed * 2654435761 % (2 ** order - 1)) + 1
    out = np.empty(n)
    for i in range(n):
        bit = ((state >> (taps[0] - 1)) ^ (state >> (taps[1] - 1))) & 1
        state = ((state << 1) | bit) & (2 ** order - 1)
        out[i] = 1.0 if bit else -1.0
    return out


def disturbance(spec, t):
    """Software disturbance torque on the joint [Nm]: dist:amp=3,t0=10,T=1"""
    if not spec:
        return np.zeros_like(t)
    kind, kw = parse(spec)
    if kind != "dist":
        raise ValueError(spec)
    t0, T, A = kw.get("t0", 10.0), kw.get("T", 1.0), kw.get("amp", 3.0)
    return np.where((t >= t0) & (t < t0 + T), A, 0.0)
