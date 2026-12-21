"""500 Hz experiment loop shared by the virtual plant and the robot (plan section 11).

Controllers:
  fw_torque_match   C0: current deployment. Joint PD converted to motor PD (torque_match, Eq. 32), sent to the
                    drive every 20 ms; the drive runs the motor PD in between.
  <gains name>      engine controllers from config/gains/<model>.yaml (pd, pp, obs_pp, lqr, lqg, ...+dob..)
  sysid             weak PD + excitation torque on the test axis (closed-loop identification)
Every engine output goes through the lower layer: tau_m = J_a(q)^-T tau_j (or the zero-pose J_a when
jacobian="zero", the deliberate modelling-error condition).
"""
from __future__ import annotations

import json
import os
import signal as sig
import time
from datetime import datetime

import numpy as np

from . import AXES, LOGS, load_yaml
from . import signals as S
from .controllers import AnkleController
from .kinematics import AnkleLinkage


SYSID_KP, SYSID_KD = 40.0, 2.0       # weak PD on the excited axis (closed-loop identification)


def policy_hold(t, x, period=0.02):
    """Sample-and-hold at the policy rate."""
    tk = np.floor(t / period + 1e-9) * period
    return np.interp(tk, t, x)


class TorqueMatch:
    """igris_c_gmt_public_joint ParallelJointController torque_match for one ankle (C0)."""

    def __init__(self, kin, kp_joint, kd_joint, R):
        self.kin, self.Kj, self.Dj = kin, np.asarray(kp_joint, float), np.asarray(kd_joint, float)
        tm = R["torque_match"]
        self.kp_rng, self.kd_rng, self.max_err = tm["motor_kp_range"], tm["motor_kd_range"], tm["max_motor_position_error_rad"]
        side = f"{kin.side}_ankle"
        self.mmin, self.mmax = np.array(R["motor_position_min"][side]), np.array(R["motor_position_max"][side])

    def command(self, q_target, q, theta, thetadot, J):
        Ji = np.linalg.inv(J)
        kpm = np.clip(np.diag(Ji.T @ np.diag(self.Kj) @ Ji), *self.kp_rng)
        kdm = np.clip(np.diag(Ji.T @ np.diag(self.Dj) @ Ji), *self.kd_rng)
        dqs = Ji @ thetadot
        taus = self.Kj * (q_target - q) + self.Dj * (0.0 - dqs)
        taum = Ji.T @ taus
        qmt = theta + (taum + kdm * thetadot) / kpm
        qmt = np.clip(np.clip(qmt, theta - self.max_err, theta + self.max_err), self.mmin, self.mmax)
        return dict(q=qmt, dq=np.zeros(2), kp=kpm, kd=kdm, tau=np.zeros(2)), taus


def load_gains(model_tag="active"):
    from . import CONFIG
    return load_yaml(os.path.join(CONFIG, "gains", f"{model_tag}.yaml"))


def run(backend, controller, refs, duration, *, Ts=0.002, excitation=None, exc_axis=0, disturbance=None,
        dist_axis=0, jacobian="exact", gains=None, tag="", log_dir=None, meta_extra=None, quiet=False,
        friction_ff=0.0, friction_ff_vel=0.05):
    """refs: (spec_pitch, spec_roll). Returns the log dict (also saved as npz)."""
    R = load_yaml("robot.yaml")
    Rf = load_yaml("reference.yaml")
    sf = R["safety"]
    kin = AnkleLinkage(backend.side)
    J0 = kin.jacobian(np.zeros(2))
    n = int(round(duration / Ts))
    t = np.arange(n) * Ts
    rr = np.stack([policy_hold(t, S.reference(refs[i], t)) for i in range(2)], 1)
    exc = np.zeros((n, 2))
    if excitation:
        exc[:, exc_axis] = S.excitation(excitation, t)
    dist = np.zeros((n, 2))
    if disturbance:
        dist[:, dist_axis] = S.disturbance(disturbance, t)

    # controller
    tm = None
    if controller == "fw_torque_match":
        tm = TorqueMatch(kin, Rf["kp"], Rf["kd"], R)
        ctrl = None
    else:
        G = gains or load_gains()
        if controller == "sysid":
            from .design import pd
            ctrl_params = {}
            for i, ax in enumerate(AXES):
                m = dict(J=0.09, B=0.0, k=0.0, nd=0, Ts=Ts)
                kp, kd = (SYSID_KP, SYSID_KD) if i == exc_axis else (Rf["kp"][i], Rf["kd"][i])
                ctrl_params[ax] = pd(m, kp, kd, sf["joint_torque_limit"], "sysid")
            ctrl = AnkleController(ctrl_params, "sysid")
        else:
            if controller not in G["controllers"]:
                raise SystemExit(f"unknown controller {controller}; available: {sorted(G['controllers'])}")
            ctrl = AnkleController(G["controllers"][controller], controller)

    backend.start(np.array([rr[0, 0], rr[0, 1]]))
    if backend.realtime:
        _align(backend, kin, rr[0], R["hold"]["settle_s"] + 3.0)
    m0 = backend.read()
    q0, _, _ = kin.state(m0["theta"], m0["thetadot"])
    if ctrl is not None:
        ctrl.reset(q0)

    keys = dict(t=2, r=2, q=2, qd=2, theta=2, thetadot=2, tau_j=2, tau_m=2, tau_est=2, exc=2, dist=2, d_hat=2, xi=2,
                x_ref=4, x_hat=6, q_foot=2, q_motor=2, loop_dt=1, age=1, temp=2)
    L = {k: np.full((n, w), np.nan) for k, w in keys.items()}
    stop = dict(why=None)
    if backend.realtime:
        sig.signal(sig.SIGINT, lambda *_: stop.__setitem__("why", "Ctrl+C"))
    tau_cap = sf["torque_fraction"] * sf["motor_torque_limit"]
    side = f"{backend.side}_ankle"
    mlo = np.array(R["motor_position_min"][side]) + sf["motor_limit_margin"]
    mhi = np.array(R["motor_position_max"][side]) - sf["motor_limit_margin"]
    cmd = None
    err_time = 0.0
    t_next = time.monotonic()
    t_prev = t_next
    for k in range(n):
        if backend.realtime:
            t_next += Ts
            while True:
                dtw = t_next - time.monotonic()
                if dtw <= 0:
                    break
                time.sleep(min(dtw, 0.0005) if dtw > 0.0007 else 0)
        now = time.monotonic()
        m = backend.read()
        q, qd, J = kin.state(m["theta"], m["thetadot"])
        r = rr[k]
        # safety
        why = stop["why"]
        big = np.degrees(np.abs(q - r).max()) > sf["max_tracking_error_deg"]
        err_time = err_time + Ts if big else 0.0
        if err_time > sf.get("tracking_error_time_s", 0.3):
            why = why or f"tracking error {np.degrees(np.abs(q - r).max()):.1f} deg for {err_time:.2f}s"
        if (m["theta"] < mlo).any() or (m["theta"] > mhi).any():
            why = why or "motor near position limit"
        if m["age"] > sf.get("stale_abort_s", sf["stale_state_s"]):
            why = why or f"stale state {m['age'] * 1e3:.0f} ms"
        tv = m["temp"][m["temp"] < sf["invalid_temp_c"]]
        if tv.size and tv.max() > sf["max_temp_c"]:
            why = why or f"temperature {tv.max():.0f} C"
        if why:
            stop["why"] = why
            break
        # control
        if tm is not None:
            if cmd is None or k % int(round(R["torque_match"]["update_period"] / Ts)) == 0:
                cmd, tau_j = tm.command(r, q, m["theta"], m["thetadot"], J)
            tau_m = cmd["kp"] * (cmd["q"] - m["theta"]) + cmd["kd"] * (0.0 - m["thetadot"])
            tau_j = J.T @ tau_m
        else:
            tau_j = ctrl.step(q, qd, r) + exc[k] + dist[k]
            if friction_ff:                     # identification only: cancel Coulomb so the linear part is measured
                tau_j[exc_axis] += friction_ff * np.tanh(qd[exc_axis] / friction_ff_vel)
            tau_j = np.clip(tau_j, -sf["joint_torque_limit"], sf["joint_torque_limit"])
            Jc = J if jacobian == "exact" else J0
            tau_m = np.clip(np.linalg.solve(Jc.T, tau_j), -tau_cap, tau_cap)
            cmd = dict(q=m["theta"].copy(), dq=np.zeros(2), kp=np.zeros(2), kd=np.full(2, sf["safety_kd"]), tau=tau_m)
        backend.send(cmd)
        # log
        L["t"][k] = [t[k], m["t"]]
        L["r"][k], L["q"][k], L["qd"][k] = r, q, qd
        L["theta"][k], L["thetadot"][k], L["tau_est"][k] = m["theta"], m["thetadot"], m["tau_est"]
        L["tau_j"][k], L["tau_m"][k], L["exc"][k], L["dist"][k] = tau_j, tau_m, exc[k], dist[k]
        L["loop_dt"][k], L["age"][k], L["temp"][k] = now - t_prev, m["age"], m["temp"]
        t_prev = now
        if ctrl is not None:
            inf = ctrl.info()
            L["d_hat"][k] = [i["d_hat"] for i in inf]
            L["xi"][k] = [i["xi"] for i in inf]
            L["x_ref"][k] = np.concatenate([i["x_ref"] for i in inf])
            xh = np.full(6, np.nan)
            for a, i in enumerate(inf):
                xh[3 * a:3 * a + len(i["x_hat"])] = i["x_hat"]
            L["x_hat"][k] = xh
        tr = backend.truth()
        if tr is not None:
            L["q_foot"][k], L["q_motor"][k] = tr["q_foot"], tr["q_motor"]
    kend = k + 1 if stop["why"] is None else k
    # Robot: also after a normal end, so the last LowCmd is always a position hold. Otherwise a torque-mode
    # controller leaves kp=0, tau=tau_m as the last command for the 5 s+ pause before the next run, and what the
    # firmware does with a stale LowCmd is not verified.
    if stop["why"] or backend.realtime:
        _safe_hold(backend, kin)
    L = {kk: v[:kend] for kk, v in L.items()}
    meta = dict(controller=controller, refs=list(refs), duration=duration, Ts=Ts, excitation=excitation, exc_axis=exc_axis,
                disturbance=disturbance, dist_axis=dist_axis, jacobian=jacobian, friction_ff=friction_ff, backend=type(backend).__name__,
                side=backend.side, aborted=stop["why"], time=datetime.now().isoformat(timespec="seconds"),
                gains_model=(gains or {}).get("meta", {}).get("model_source") if controller not in ("fw_torque_match",) else None)
    meta.update(meta_extra or {})
    if hasattr(backend, "plant"):
        meta["condition"] = getattr(backend, "condition", None)
    L["meta"] = json.dumps(meta)
    d = log_dir or os.path.join(LOGS, datetime.now().strftime("%Y%m%d"))
    os.makedirs(d, exist_ok=True)
    name = f"{datetime.now().strftime('%H%M%S')}_{'sim' if not backend.realtime else 'real'}_{controller}_{tag or 'run'}.npz"
    path = os.path.join(d, name)
    np.savez_compressed(path, **L)
    if not quiet:
        print(f"[{controller}] {kend}/{n} steps" + (f"  ABORT: {stop['why']}" if stop["why"] else "") + f"  -> {path}")
    L["path"] = path
    return L


def _align(backend, kin, q_target, seconds):
    """Robot only: move the ankle to the first reference with the hold PD (smoothstep), then settle."""
    m = backend.read()
    th0 = m["theta"].copy()
    th1 = kin.motor_from_joint(np.asarray(q_target, float), th0)
    kp, kd = backend.hold_gains()
    T = 3.0
    t0 = time.monotonic()
    print(f"[align] ankle -> {np.degrees(q_target).round(1)} deg over {T:.0f}s, settle {seconds - T:.0f}s")
    while (el := time.monotonic() - t0) < seconds:
        x = np.clip(el / T, 0, 1)
        x = x * x * (3 - 2 * x)
        backend.send(dict(q=th0 + (th1 - th0) * x, dq=np.zeros(2), kp=kp, kd=kd, tau=np.zeros(2)))
        time.sleep(0.002)


def _safe_hold(backend, kin, seconds=1.0):
    """After an abort: hold the current motor angles with the hold gains (robot) / damped hold (sim)."""
    m = backend.read()
    if hasattr(backend, "hold_gains"):
        kp, kd = backend.hold_gains()
    else:
        kp, kd = np.full(2, 300.0), np.full(2, 2.5)
    cmd = dict(q=m["theta"].copy(), dq=np.zeros(2), kp=kp, kd=kd, tau=np.zeros(2))
    steps = int(seconds / 0.002)
    for _ in range(steps):
        backend.send(cmd)
        if backend.realtime:
            time.sleep(0.002)
