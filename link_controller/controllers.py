"""Upper layer runtime: the per-axis engine (mirrored line by line in cpp/src/axis_engine.cpp).

Step k (called every Ts with the encoder-derived joint state):
  1. estimator      measured: x = [q, qd]
                    observer/kalman (current form): x_bar = A x_prev + B u_{k-1-nd};  x = x_bar + L (q - C x_bar)
  2. feedback       u_fb = -Kx x[0:2] - Kh h - Kr x_r - Ki xi + N r - Kd d_kf
  3. DOB            d_hat = QP[q] - Q[u_{k-ndob}];   u = u_fb - clip(d_hat)
  3b. matching      u += u_const + kv qd_hat   (keep what Isaac also has: foot gravity, its damping; plan 12-07)
  5. output         u_out = clip(u + fc tanh(qd_r / fc_eps))  (friction feedforward on the desired velocity, P2 Lec7
                    Fig. 3; not stored in the history, so the DOB / KF do not count it twice)
                    u += J qdd_r + B qd_r + k q_r + b   (plant-inverse feedforward of the Isaac reference model, optional)
  4. clamp |u| <= u_max, push u into the history, x_r <- Ar x_r + Br (r + r_offset),  xi <- clip(xi + Ts (q_hat - q_r))
"""
from __future__ import annotations

import numpy as np

from . import AXES


class IIR2:
    """Direct form II transposed, 2nd order: y = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2) x."""

    def __init__(self, b, a):
        a0 = a[0]
        self.b = np.array(b, float) / a0
        self.a = np.array(a, float) / a0
        self.s = np.zeros(2)

    def reset(self, x0=0.0):
        # steady state for constant input x0
        g = self.b.sum() / self.a.sum()
        y0 = g * x0
        self.s[1] = self.b[2] * x0 - self.a[2] * y0
        self.s[0] = self.b[1] * x0 - self.a[1] * y0 + self.s[1]

    def step(self, x):
        y = self.b[0] * x + self.s[0]
        self.s[0] = self.b[1] * x - self.a[1] * y + self.s[1]
        self.s[1] = self.b[2] * x - self.a[2] * y
        return y


class AxisEngine:
    def __init__(self, p):
        self.p = p
        self.Ts, self.nd, self.u_max = float(p["Ts"]), int(p["nd"]), float(p["u_max"])
        e = p["estimator"]
        self.est = e["type"]
        if self.est != "measured":
            self.A, self.B = np.array(e["A"], float), np.array(e["B"], float)
            self.C, self.L = np.array(e["C"], float), np.array(e["L"], float)
        f = p["feedback"]
        self.Kx, self.Kh, self.Kr = np.array(f["Kx"], float), np.array(f["Kh"], float), np.array(f["Kr"], float)
        self.Ki, self.N, self.Kd = float(f["Ki"]), float(f["N"]), float(f.get("Kd", 0.0))
        self.Ar, self.Br = np.array(p["reference"]["A"], float), np.array(p["reference"]["B"], float)
        self.xi_lim = float(p["integral"]["limit"])
        d = p["dob"]
        self.dob = bool(d["enabled"])
        self.nd_dob = int(d["nd"])
        if self.dob:
            self.Q, self.QP, self.d_max = IIR2(d["q"]["b"], d["q"]["a"]), IIR2(d["qp"]["b"], d["qp"]["a"]), float(d["d_max"])
        mt = p.get("match") or {}
        self.u_const, self.kv, self.r_off = float(mt.get("u_const", 0.0)), float(mt.get("kv", 0.0)), float(mt.get("r_offset", 0.0))
        self.ff = np.array(mt["ff"], float) if mt.get("ff") is not None else None   # [J, B, k, b] or None
        self.fc, self.fc_eps = float(mt.get("fc", 0.0)), float(mt.get("fc_eps", 0.02))
        self.H = max(self.nd + 1, self.nd_dob, 1)
        self.reset()

    def reset(self, q0=0.0, u0=0.0):
        n = 2 if self.est != "kalman" else 3
        self.x = np.zeros(n)
        self.x[0] = q0
        self.hist = np.full(self.H, float(u0))
        self.xr = np.array([q0, 0.0])
        self.xi = 0.0
        self.d_hat = 0.0
        if self.dob:
            self.Q.reset(u0)
            self.QP.reset(q0)                   # DC gain of Q P_n^-1 is k_n (0 for a free joint)
        self.u = float(u0)

    def step(self, q, qd, r):
        # 1. estimator
        if self.est == "measured":
            self.x[0], self.x[1] = q, qd
        else:
            u_prev = self.hist[self.nd]          # u_{k-1-nd}
            xb = self.A @ self.x + self.B * u_prev
            self.x = xb + self.L * (q - self.C @ xb)
        d_kf = self.x[2] if self.est == "kalman" else 0.0
        # 2. state feedback
        h = self.hist[: self.nd]
        u = (-self.Kx @ self.x[:2] - (self.Kh @ h if self.nd else 0.0) - self.Kr @ self.xr - self.Ki * self.xi
             + self.N * r - self.Kd * d_kf)
        # 3. disturbance observer
        if self.dob:
            dh = self.QP.step(q) - self.Q.step(self.hist[self.nd_dob - 1])
            self.d_hat = float(np.clip(dh, -self.d_max, self.d_max))
            u -= self.d_hat
        # 3b. matching terms (gravity add-back, damping difference)
        u += self.u_const + self.kv * self.x[1]
        if self.ff is not None:
            xr_next = self.Ar @ self.xr + self.Br * (r + self.r_off)
            Jf, Bf, kf, bf = self.ff
            u += Jf * (xr_next[1] - self.xr[1]) / self.Ts + Bf * self.xr[1] + kf * self.xr[0] + bf
        # 4. output, memories
        u = float(np.clip(u, -self.u_max, self.u_max))
        self.hist = np.roll(self.hist, 1)
        self.hist[0] = u
        e = self.x[0] - self.xr[0]
        self.xr = self.Ar @ self.xr + self.Br * (r + self.r_off)
        if self.xi_lim > 0:
            self.xi = float(np.clip(self.xi + self.Ts * e, -self.xi_lim, self.xi_lim))
        else:
            self.xi = 0.0
        self.u = u
        if self.fc != 0.0:
            # friction feedforward outside the estimator / DOB input (P2 Lec7 Fig. 3: added after the DOB tap). The DOB
            # and KF see it as part of the disturbance, so they keep removing only what the feedforward misses; inside
            # their input it would be counted twice (12-14). Desired velocity = reference model one step ahead.
            u = float(np.clip(u + self.fc * np.tanh(self.xr[1] / self.fc_eps), -self.u_max, self.u_max))
        return u

    def info(self):
        return dict(x_hat=self.x.copy(), x_ref=self.xr.copy(), xi=self.xi, d_hat=self.d_hat,
                    d_kf=(self.x[2] if self.est == "kalman" else 0.0))

    # -------- linear-analysis helpers (design/analysis.py probes the engine as a linear map)
    def get_state(self):
        parts = [self.x, self.hist, self.xr, [self.xi]]
        if self.dob:
            parts += [self.Q.s, self.QP.s]
        return np.concatenate([np.ravel(p) for p in parts]).astype(float)

    def set_state(self, s):
        i = 0
        n = len(self.x)
        self.x = s[i:i + n].copy(); i += n
        self.hist = s[i:i + self.H].copy(); i += self.H
        self.xr = s[i:i + 2].copy(); i += 2
        self.xi = float(s[i]); i += 1
        if self.dob:
            self.Q.s = s[i:i + 2].copy(); i += 2
            self.QP.s = s[i:i + 2].copy(); i += 2


class AnkleController:
    """Two independent axis engines (pitch, roll)."""

    def __init__(self, params, name=None):
        self.name = name or params[AXES[0]]["name"]
        self.eng = [AxisEngine(params[ax]) for ax in AXES]

    def reset(self, q0):
        for i, e in enumerate(self.eng):
            e.reset(q0[i])

    def step(self, q, qd, r):
        return np.array([e.step(q[i], qd[i], r[i]) for i, e in enumerate(self.eng)])

    def info(self):
        return [e.info() for e in self.eng]
