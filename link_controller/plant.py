"""Virtual plant: the real ankle with its non-idealities, for simulation results and pre-tests.

Model (per side, two motors):
  motors (flange coords)  Jr thdd = tau_fw - b thd - f_coulomb/stribeck(thd) - J_a^-T tau_s
  linkage                 q_m = FK(theta)      (motor-implied joint angle, J_a re-evaluated every control step)
  backlash per joint axis tau_s = k (delta - h sgn delta) + c (qd_m - qd_f)   if |delta| > h, else 0,  delta = q_m - q_f
  foot (joint coords)     J_f qdd_f = tau_s - k_g q_f - bias - b_f qd_f + tau_ext
  drive (firmware)        tau_fw = kp (th* - th) + kd (thd* - thd) + tau_ff   (same fields as LowCmd motor cmd),
                          evaluated every substep, command applied after `command_delay_steps` control periods,
                          clipped at the motor torque limit, plus torque ripple
  sensors                 encoder angle / velocity of the motors + noise (no sensor on the foot side)
The controller only sees the encoders, exactly as on the robot. `truth()` exposes the foot side for evaluation.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from . import load_yaml
from .kinematics import AnkleLinkage


class VirtualPlant:
    def __init__(self, cfg=None, condition="nominal", Ts=0.002, seed=0, side=None, overrides=None):
        c = dict(cfg or load_yaml("plant_sim.yaml"))
        c.update((c.get("sides") or {}).get(side or c["side"]) or {})
        cond = (c.get("conditions") or {}).get(condition) or {}
        c.update(overrides or {})
        self.c, self.Ts = c, Ts
        self.kin = AnkleLinkage(side or c["side"])
        self.dt = float(c["substep"])
        self.nsub = max(1, int(round(Ts / self.dt)))
        self.dt = Ts / self.nsub
        self.Jr = float(c["rotor_inertia"])
        self.Fc, self.Fst, self.vst = float(c["motor_coulomb"]), float(c["motor_stribeck"]), float(c["motor_stribeck_vel"])
        self.bm, self.vstick = float(c["motor_viscous"]), float(c["stick_vel"])
        self.tau_lim = float(c["motor_torque_limit"])
        self.Jf = np.array(c["foot_inertia"], float) + np.array(cond.get("load_inertia", [0, 0]), float)
        self.kg = np.array(c["foot_gravity_stiffness"], float)
        self.bias = np.array(c["foot_gravity_bias"], float) + np.array(cond.get("load_gravity_bias", [0, 0]), float)
        self.bf = np.array(c["foot_viscous"], float)
        self.h = np.array(c["backlash_half_gap"], float)
        self.ks, self.cs = float(c["contact_stiffness"]), float(c["contact_damping"])
        self.nd = int(c["command_delay_steps"])
        self.rng = np.random.default_rng(seed)
        self.tau_ext = np.zeros(2)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, q0=(0.0, 0.0)):
        q0 = np.asarray(q0, float)
        self.th = self.kin.motor_from_joint(q0)
        self.thd = np.zeros(2)
        # foot rests where gravity pushes it inside the gap (static equilibrium of the foot side)
        self.qf = q0.copy()
        self.qfd = np.zeros(2)
        self.cmd_q = deque([self._idle()] * self.nd)
        self.tau_applied = np.zeros(2)
        self.t = 0.0
        self.qm = q0.copy()
        self.qmd = np.zeros(2)
        self.tau_s = np.zeros(2)
        self._fk_guess = q0.copy()

    @staticmethod
    def _idle():
        return dict(q=np.zeros(2), dq=np.zeros(2), kp=np.zeros(2), kd=np.zeros(2), tau=np.zeros(2))

    def set_external_torque(self, tau_joint):
        self.tau_ext = np.asarray(tau_joint, float)

    # ------------------------------------------------------------------ step
    def step(self, cmd):
        """cmd = dict(q, dq, kp, kd, tau) per motor (LowCmd semantics). Advances one control period."""
        self.cmd_q.append({k: np.asarray(v, float).copy() for k, v in cmd.items()})
        cur = self.cmd_q.popleft() if self.nd > 0 else self.cmd_q.pop()
        ripple = self.rng.normal(0.0, self.c["torque_noise_std"], 2)
        q0 = self.kin.joint_from_motor(self.th, self._fk_guess)
        if q0 is None:
            raise RuntimeError("plant FK failed")
        self._fk_guess = q0
        J = self.kin.jacobian(q0, self.th)
        Ji = np.linalg.inv(J)
        th0 = self.th.copy()
        for _ in range(self.nsub):
            tau = cur["kp"] * (cur["q"] - self.th) + cur["kd"] * (cur["dq"] - self.thd) + cur["tau"]
            tau = np.clip(tau, -self.tau_lim, self.tau_lim) + ripple
            qm = q0 + Ji @ (self.th - th0)
            qmd = Ji @ self.thd
            d = qm - self.qf
            contact = np.abs(d) > self.h
            tau_s = np.where(contact, self.ks * (d - self.h * np.sign(d)) + self.cs * (qmd - self.qfd), 0.0)
            net = tau - self.bm * self.thd - np.linalg.solve(J.T, tau_s)
            # motors: Karnopp stick-slip with Stribeck
            v_old = self.thd.copy()
            for i in range(2):
                v = self.thd[i]
                if abs(v) < self.vstick and abs(net[i]) <= self.Fst:
                    self.thd[i] = 0.0
                    continue
                s = np.sign(v) if abs(v) >= self.vstick else np.sign(net[i])
                f = (self.Fc + (self.Fst - self.Fc) * np.exp(-(v / self.vst) ** 2)) * s
                vn = v + self.dt * (net[i] - f) / self.Jr
                if v != 0.0 and np.sign(vn) != np.sign(v) and abs(net[i]) <= self.Fst:
                    vn = 0.0                                   # friction cannot reverse the motion
                self.thd[i] = vn
            self.th = self.th + self.dt * self.thd
            # foot side
            acc_f = (tau_s - self.kg * self.qf - self.bias - self.bf * self.qfd + self.tau_ext) / self.Jf
            self.qfd = self.qfd + self.dt * acc_f
            self.qf = self.qf + self.dt * self.qfd
            self.tau_applied, self.qm, self.qmd, self.tau_s = tau, qm, qmd, tau_s
            _ = v_old
        self.t += self.Ts

    # ------------------------------------------------------------------ sensors / truth
    def measure(self):
        c = self.c
        th = self.th + self.rng.normal(0.0, c["encoder_noise_std"], 2)
        thd = self.thd + self.rng.normal(0.0, c["encoder_vel_noise_std"], 2)
        return dict(theta=th, thetadot=thd, tau_est=self.tau_applied.copy(), t=self.t)

    def truth(self):
        return dict(q_foot=self.qf.copy(), qd_foot=self.qfd.copy(), q_motor=self.qm.copy(), qd_motor=self.qmd.copy(),
                    tau_backlash=self.tau_s.copy(), tau_motor=self.tau_applied.copy())
