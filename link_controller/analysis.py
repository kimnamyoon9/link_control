"""Model analysis (course item 3) and closed-loop analysis of any engine controller.

Open loop   : poles, controllability / observability ranks (plain, delay-augmented, disturbance-augmented),
              continuous Lyapunov for the open loop when it is stable.
Closed loop : the engine (controllers.AxisEngine) is linear while no clamp is active, so its state map is
              obtained exactly by probing it with unit vectors; composed with the discrete nominal plant
              (input delay included) this gives A_cl for EVERY controller, including observers and DOB.
              -> poles, discrete Lyapunov P (A_cl^T P A_cl - P = -I), spectral-radius robustness maps.
Nonlinear   : PD + Coulomb friction, V = 1/2 J qd^2 + 1/2 kp e^2, Vdot = -kd qd^2 - Fc|qd| <= 0,
              LaSalle -> |e| <= Fc / kp.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .controllers import AxisEngine
from .design import c2d, continuous, delay_augmented, discrete


def ctrb(A, B):
    n = A.shape[0]
    return np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(n)])


def obsv(A, C):
    n = A.shape[0]
    return np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(n)])


def open_loop(m):
    A, B = continuous(m)
    C = np.array([[1.0, 0.0]])
    Ad, Bd = discrete(m)
    Az, Bz = delay_augmented(Ad, Bd, m["nd"])
    Cz = np.zeros((1, Az.shape[0])); Cz[0, 0] = 1
    # disturbance-augmented (d as a constant input disturbance)
    Ae = np.zeros((3, 3)); Ae[:2, :2], Ae[:2, 2:3], Ae[2, 2] = Ad, Bd, 1.0
    Ce = np.array([[1.0, 0, 0]])
    out = dict(poles_s=np.linalg.eigvals(A), poles_z=np.linalg.eigvals(Ad),
               rank_ctrb=np.linalg.matrix_rank(ctrb(A, B)), rank_obsv=np.linalg.matrix_rank(obsv(A, C)),
               rank_ctrb_delay=np.linalg.matrix_rank(ctrb(Az, Bz)), n_delay=Az.shape[0],
               rank_obsv_delay=np.linalg.matrix_rank(obsv(Az, Cz)),
               rank_obsv_dist=np.linalg.matrix_rank(obsv(Ae, Ce)),
               cond_ctrb=np.linalg.cond(ctrb(A, B)), cond_obsv=np.linalg.cond(obsv(A, C)))
    if np.all(np.real(out["poles_s"]) < 0):
        out["lyap_open_P"] = sla.solve_continuous_lyapunov(A.T, -np.eye(2))
    return out


def closed_loop_matrix(params, m_plant):
    """Exact A_cl of [plant x(2); engine state] with r = 0 for the plant model m_plant."""
    eng = AxisEngine(params)
    eng.reset(0.0)
    Ad, Bd = discrete(m_plant)
    nd = m_plant["nd"]
    ns = len(eng.get_state())
    N = 2 + nd + ns                       # [plant x; plant input-delay buffer; engine state]

    def f(s):
        x, b, es = s[:2], s[2:2 + nd], s[2 + nd:]
        eng.set_state(es.copy())
        u = eng.step(x[0], x[1], 0.0)
        ud = u if nd == 0 else b[nd - 1]
        xn = Ad @ x + Bd[:, 0] * ud
        bn = np.concatenate([[u], b[:-1]]) if nd else b
        return np.concatenate([xn, bn, eng.get_state()])

    eps = 1e-6
    big = eng.u_max
    eng.u_max = 1e12                      # analysis of the linear part
    if eng.dob:
        eng.d_max = 1e12
    if eng.xi_lim > 0:
        eng.xi_lim = 1e12
    A = np.zeros((N, N))
    base = f(np.zeros(N))
    for j in range(N):
        e = np.zeros(N); e[j] = eps
        A[:, j] = (f(e) - base) / eps
    eng.u_max = big
    return A


def closed_loop_report(params, m_plant):
    A = closed_loop_matrix(params, m_plant)
    ev = np.linalg.eigvals(A)
    rho = float(np.max(np.abs(ev)))
    out = dict(spectral_radius=rho, stable=rho < 1.0, eig=ev)
    if rho < 1.0:
        P = sla.solve_discrete_lyapunov(A.T, np.eye(A.shape[0]))
        out.update(lyap_P_min_eig=float(np.min(np.linalg.eigvalsh((P + P.T) / 2))),
                   lyap_P_max_eig=float(np.max(np.linalg.eigvalsh((P + P.T) / 2))))
    # dominant continuous-equivalent poles (excluding the near-zero delay poles)
    s = np.log(ev[np.abs(ev) > 1e-6].astype(complex)) / m_plant["Ts"]
    out["dominant_s"] = s[np.argsort(-np.real(s))][:4]
    return out


def robustness_map(params, m_nom, J_scales=(0.7, 0.85, 1.0, 1.15, 1.3), delays=(1, 2, 3, 4)):
    """Spectral radius of the closed loop when the plant inertia / delay differ from the design model."""
    rows = []
    for js in J_scales:
        for nd in delays:
            m = dict(m_nom, J=m_nom["J"] * js, nd=nd)
            p = dict(params)
            rows.append((js, nd, float(np.max(np.abs(np.linalg.eigvals(closed_loop_matrix(p, m)))))))
    return np.array(rows)


def lasalle_deadband_deg(coulomb, kp):
    return float(np.degrees(coulomb / kp))
