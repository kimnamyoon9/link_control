"""Lower layer: closed-chain ankle kinematics (crank-rod x2).

Same equations as igris_c_gmt_public_joint src/kinematics/parallel_linkage.cpp and hangman/real/gmt_ctrl.py:
  motor_from_joint : closed-form IK (atan2 + acos), theta_m = g(q)
  jacobian         : J_a = d theta_m / d q (central difference)
  joint_from_motor : Newton FK, q = f(theta_m)
Torque / velocity maps used by the controller:
  qdot  = J_a^-1 thetadot_m,      tau_m = J_a^-T tau_j
"""
from __future__ import annotations

import numpy as np

from . import load_yaml


def _Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _wrap(a):
    return float(np.remainder(a + np.pi, 2 * np.pi) - np.pi)


class AnkleLinkage:
    def __init__(self, side="left", path="parallel_linkage.yaml"):
        node = load_yaml(path)["parallel_linkage"][f"{side}_ankle"]
        assert node["kind"] == "ankle"
        self.side = side
        self.a = np.array(node["pitch_origin_in_knee"], float)
        self.mot = [dict(pivot=np.array(m["pivot"], float), crank=np.array(m["crank"], float),
                         anchor=np.array(m["anchor"], float), L=float(m["length"])) for m in node["motors"]]
        self._guess = np.zeros(2)

    # ---------------------------------------------------------------- IK (closed form)
    def motor_from_joint(self, q, hint=(0.0, 0.0)):
        out = np.zeros(2)
        Rq = _Ry(q[0]) @ _Rx(q[1])
        for i, m in enumerate(self.mot):
            d = self.a + Rq @ m["anchor"] - m["pivot"]
            r = m["crank"]
            A = d[0] * r[0] + d[2] * r[2]
            B = d[0] * r[2] - d[2] * r[0]
            K = 0.5 * (d @ d + r @ r - m["L"] ** 2) - d[1] * r[1]
            rho = np.hypot(A, B)
            if rho < 1e-12 or abs(K / rho) > 1.0:
                return None
            phi, al = np.arctan2(B, A), np.arccos(K / rho)
            h = hint[i]
            c1, c2 = _wrap(phi + al - h), _wrap(phi - al - h)
            out[i] = h + (c1 if abs(c1) <= abs(c2) else c2)
        return out

    def jacobian(self, q, hint=None, h=1e-6):
        """J_a = d theta_m / d q (2x2)."""
        q = np.asarray(q, float)
        hint = self.motor_from_joint(q) if hint is None else hint
        J = np.zeros((2, 2))
        for k in range(2):
            p, n = q.copy(), q.copy()
            p[k] += h
            n[k] -= h
            a, b = self.motor_from_joint(p, hint), self.motor_from_joint(n, hint)
            if a is None or b is None:
                return None
            J[:, k] = (a - b) / (2 * h)
        return J

    # ---------------------------------------------------------------- FK (Newton)
    def joint_from_motor(self, theta, guess=None, iters=30, tol=1e-11):
        q = np.array(self._guess if guess is None else guess, float)
        theta = np.asarray(theta, float)
        for _ in range(iters):
            m = self.motor_from_joint(q, theta)
            J = self.jacobian(q, theta)
            if m is None or J is None:
                return None
            r = theta - m
            if r @ r < tol * tol:
                self._guess = q
                return q
            q = q + np.linalg.solve(J, r)
        return None

    def state(self, theta, thetadot, guess=None):
        """Encoder -> joint state: q, qdot, J_a (J_a evaluated at q)."""
        q = self.joint_from_motor(theta, guess)
        if q is None:
            q = self.joint_from_motor(theta, np.zeros(2))
        if q is None:
            raise RuntimeError(f"FK failed at motor angles {np.degrees(theta)} deg")
        J = self.jacobian(q, theta)
        qd = np.linalg.solve(J, np.asarray(thetadot, float))
        return q, qd, J

    @staticmethod
    def joint_to_motor_torque(J, tau_j):
        """tau_m = J_a^-T tau_j (power balance tau_j . qdot = tau_m . thetadot)."""
        return np.linalg.solve(J.T, np.asarray(tau_j, float))

    @staticmethod
    def motor_to_joint_torque(J, tau_m):
        return J.T @ np.asarray(tau_m, float)

    def jacobian_table(self, pitch=np.radians(np.arange(-35, 36, 5)), roll=np.radians(np.arange(-18, 19, 3))):
        """J_a entries and condition number over the range (plan section 3)."""
        rows = []
        for p in pitch:
            for r in roll:
                J = self.jacobian(np.array([p, r]))
                if J is None:
                    continue
                rows.append((p, r, *J.ravel(), np.linalg.det(J), np.linalg.cond(J)))
        return np.array(rows)
