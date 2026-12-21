"""Target behaviour: the Isaac Lab ankle the policy was trained with (plan section 2.3).

IsaacAnkle reproduces igris_twist_lab DelayedDCMotorWithSlack + Isaac Lab DCMotor clipping + PhysX joint
friction on a 1-DoF joint (armature + foot inertia), stepped at the Isaac physics rate (5 ms) with the
policy target held for `decimation` steps (50 Hz). It is checked once against an Isaac Lab fixed-base
bench recording (docs/TODO.md).

  nominal()  : DR off (1 step delay, no slack)          -> "공칭 기준"
  envelope() : Monte Carlo over the training DR ranges   -> "학습 분포 띠"
  g_ref_*    : linear 2nd-order model kp / (J s^2 + kd s + kp) used by the designs
"""
from __future__ import annotations

import numpy as np

from . import AXES, load_yaml


class IsaacAnkle:
    def __init__(self, cfg=None, axis=0, *, kp_scale=1.0, kd_scale=1.0, friction_scale=1.0, armature_scale=1.0,
                 delay_steps=None, slack_half_gap=None):
        c = cfg or load_yaml("reference.yaml")
        self.c, self.i = c, axis
        self.dt, self.dec = float(c["sim_dt"]), int(c["decimation"])
        self.kp = c["kp"][axis] * kp_scale
        self.kd = c["kd"][axis] * kd_scale
        self.J = c["armature"][axis] * armature_scale + c["foot_inertia"][axis]
        self.Fs = c["static_friction"][axis] * friction_scale
        self.Fd = c["dynamic_friction"][axis] * friction_scale
        self.Fv = c["viscous_friction"][axis]
        self.kg = c["foot_gravity_stiffness"][axis]
        self.bias = c.get("foot_gravity_bias", [0.0, 0.0])[axis]
        self.tau_lim = c["effort_limit"][axis]
        self.sat = c["saturation_scale"] * self.tau_lim
        self.vlim = c["velocity_limit"][axis]
        self.delay = int(c["nominal"]["delay_steps"] if delay_steps is None else delay_steps)
        self.h = float(c["nominal"]["slack_half_gap"][axis] if slack_half_gap is None else slack_half_gap)

    def _clip(self, tau, v):
        hi = np.clip(self.sat * (1.0 - v / self.vlim), 0.0, self.tau_lim)
        lo = np.clip(self.sat * (-1.0 - v / self.vlim), -self.tau_lim, 0.0)
        return float(np.clip(tau, lo, hi))

    def physics(self, tgt, q, v, ext=0.0):
        """One 5 ms physics step: DelayedDCMotorWithSlack.compute (velocity / effort targets 0) + DC-motor clip +
        PhysX joint friction. Returns q, v, tau."""
        if abs(tgt - q) <= self.h:
            tau = 0.0
        else:
            fb = np.clip(tgt, q - self.h, q + self.h)
            tau = self.kp * (tgt - fb) + self.kd * (0.0 - v)
        tau = self._clip(tau, v)
        net = tau + ext - self.kg * q - self.bias - self.Fv * v
        # PhysX joint friction: stick if slow and the net effort is below static friction
        if abs(v) < 1e-4 and abs(net) <= self.Fs:
            v = 0.0
        else:
            fr = self.Fd * np.sign(v if abs(v) > 1e-4 else net)
            v += self.dt * (net - fr) / self.J
        q += self.dt * v
        return q, v, tau

    def simulate(self, t_cmd, q_des, q0=0.0, duration=None, tau_ext=None):
        """q_des sampled at times t_cmd (any rate) -> response on the 5 ms physics grid.
        Returns t, q, qdot, tau.  The target is resampled at the policy rate (ZOH, 50 Hz) first."""
        t_cmd, q_des = np.asarray(t_cmd, float), np.asarray(q_des, float)
        T = t_cmd[-1] if duration is None else duration
        n = int(round(T / self.dt)) + 1
        t = np.arange(n) * self.dt
        t_pol = np.floor(t / (self.dt * self.dec)) * (self.dt * self.dec)         # policy update instants
        idx = np.clip(np.searchsorted(t_cmd, t_pol + 1e-9, side="right") - 1, 0, len(t_cmd) - 1)
        target = q_des[idx]
        q, v = float(q0), 0.0
        Q, V, TAU = np.zeros(n), np.zeros(n), np.zeros(n)
        buf = [target[0]] * (self.delay + 1)
        for k in range(n):
            buf.append(target[k])
            tgt = buf[-1 - self.delay]
            buf.pop(0)
            ext = 0.0 if tau_ext is None else float(tau_ext(t[k]))
            q, v, tau = self.physics(tgt, q, v, ext)
            Q[k], V[k], TAU[k] = q, v, tau
        return t, Q, V, TAU


class IsaacAnkleOnline:
    """The nominal Isaac ankle stepped live next to the robot (GUI): feed the held target every control tick,
    the model advances on its own 5 ms physics grid with the same delay buffer as simulate()."""

    def __init__(self, axis, cfg=None, **kw):
        self.m = IsaacAnkle(cfg, axis, **kw)
        self.reset(0.0)

    def reset(self, q0, target=None):
        self.q, self.v, self.tau, self.t = float(q0), 0.0, 0.0, 0.0
        self.buf = [float(q0 if target is None else target)] * (self.m.delay + 1)

    def advance(self, target, dt):
        """Advance by dt [s] of wall time with the (policy-held) target."""
        self.t += dt
        while self.t >= self.m.dt:
            self.t -= self.m.dt
            self.buf.append(float(target))
            tgt = self.buf[-1 - self.m.delay]
            self.buf.pop(0)
            self.q, self.v, self.tau = self.m.physics(tgt, self.q, self.v)
        return self.q


def nominal(t_cmd, q_des, axis, q0=0.0, cfg=None):
    return IsaacAnkle(cfg, axis).simulate(t_cmd, q_des, q0)


def envelope(t_cmd, q_des, axis, q0=0.0, cfg=None, samples=None, seed=None):
    """Percentile band of the response over the training DR distribution."""
    c = cfg or load_yaml("reference.yaml")
    R, E = c["randomization"], c["envelope"]
    rng = np.random.default_rng(E["seed"] if seed is None else seed)
    N = int(E["samples"] if samples is None else samples)
    runs = []
    for _ in range(N):
        m = IsaacAnkle(c, axis,
                       kp_scale=rng.uniform(*R["kp_scale"]), kd_scale=rng.uniform(*R["kd_scale"]),
                       friction_scale=rng.uniform(*R["friction_scale"]), armature_scale=rng.uniform(*R["armature_scale"]),
                       delay_steps=int(rng.integers(R["delay_steps"][0], R["delay_steps"][1] + 1)),
                       slack_half_gap=rng.uniform(0.0, R["slack_half_gap_max"][axis]))
        t, q, _, _ = m.simulate(t_cmd, q_des, q0)
        runs.append(q)
    runs = np.array(runs)
    lo, hi = np.percentile(runs, E["percentiles"], axis=0)
    return t, lo, hi, runs


# ---------------------------------------------------------------- linear reference model
def g_ref_params(axis, cfg=None):
    c = cfg or load_yaml("reference.yaml")
    J = c["armature"][axis] + c["foot_inertia"][axis]
    return dict(J=J, kp=c["kp"][axis], kd=c["kd"][axis], B=c["viscous_friction"][axis],
                k=c.get("foot_gravity_stiffness", [0.0, 0.0])[axis])


def g_ref_bias(axis, cfg=None):
    """Constant foot-gravity torque of the reference (Isaac sees it too) [Nm]."""
    c = cfg or load_yaml("reference.yaml")
    return float(c.get("foot_gravity_bias", [0.0, 0.0])[axis])


def g_ref_poles(axis, cfg=None):
    p = g_ref_params(axis, cfg)
    return np.sort(np.roots([p["J"], p["kd"] + p["B"], p["kp"] + p["k"]]).real)


def g_ref_ss(axis, cfg=None):
    """x_r = [q_r, qdot_r],  J qdd_r = kp (r - q_r) - (kd + B) qdot_r - k q_r.
    The constant gravity bias is left out of the linear model (about 0.1 deg at kp 93); the nonlinear replica has it."""
    p = g_ref_params(axis, cfg)
    A = np.array([[0.0, 1.0], [-(p["kp"] + p["k"]) / p["J"], -(p["kd"] + p["B"]) / p["J"]]])
    B = np.array([[0.0], [p["kp"] / p["J"]]])
    return A, B


def deadband_deg(friction, kp):
    """LaSalle invariant set of PD + Coulomb friction: |e| <= F_c / kp (plan section 5)."""
    return np.degrees(friction / kp)


def summary(cfg=None):
    c = cfg or load_yaml("reference.yaml")
    out = {}
    for i, ax in enumerate(AXES):
        p = g_ref_params(i, c)
        poles = g_ref_poles(i, c)
        out[ax] = dict(J=p["J"], kp=p["kp"], kd=p["kd"], poles=poles.tolist(),
                       zeta=(p["kd"] + p["B"]) / (2 * np.sqrt(p["kp"] * p["J"])),
                       deadband_isaac_deg=deadband_deg(c["static_friction"][i], p["kp"]))
    return out
