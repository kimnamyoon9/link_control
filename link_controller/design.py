"""Controller design from the identified model (course items 3-6).

Every controller is expressed as parameters of ONE per-axis engine (controllers.AxisEngine, mirrored in
cpp/src/axis_engine.cpp), so the design, the Python runtime and the C++ deployment cannot drift apart:

  estimator   measured [q, qd] | Luenberger observer (current form) | Kalman filter on [q, qd, d]
  feedback    u = -Kx x_hat - Kh h - Kr x_r - Ki xi + N r - Kd d_hat_kf
              h = [u_{k-1} .. u_{k-nd}]  (input-delay states),  x_r = reference model state (Isaac G_ref),
              xi = integral of (q - q_r)
  DOB         d_hat = Q P_n^-1 [q] - Q [u_{k-nd}] ,   u <- u - d_hat
Model per axis:  G(s) = exp(-s nd Ts) / (J s^2 + B s + k).
"""
from __future__ import annotations

import copy

import numpy as np
import scipy.linalg as sla
import scipy.signal as ss

from . import AXES, load_model, load_yaml
from . import reference as ref


# ------------------------------------------------------------------ models
def axis_model(model, axis):
    m = model["axes"][axis]
    return dict(J=float(m["J"]), B=float(m["B"]), k=float(m["k"]), nd=int(m["delay_steps"]),
                Ts=float(model["Ts"]), coulomb=float(m.get("coulomb", 0.0)))


def continuous(m):
    A = np.array([[0.0, 1.0], [-m["k"] / m["J"], -m["B"] / m["J"]]])
    B = np.array([[0.0], [1.0 / m["J"]]])
    return A, B


def c2d(A, B, Ts):
    n, p = A.shape[0], B.shape[1]
    M = np.zeros((n + p, n + p))
    M[:n, :n], M[:n, n:] = A, B
    E = sla.expm(M * Ts)
    return E[:n, :n], E[:n, n:]


def discrete(m):
    return c2d(*continuous(m), m["Ts"])


def delay_augmented(Ad, Bd, nd):
    """Z = [x; u_{k-1}; ...; u_{k-nd}]."""
    n = Ad.shape[0]
    if nd == 0:
        return Ad.copy(), Bd.copy()
    N = n + nd
    A = np.zeros((N, N))
    A[:n, :n] = Ad
    A[:n, n + nd - 1:n + nd] = Bd
    for i in range(1, nd):
        A[n + i, n + i - 1] = 1.0
    B = np.zeros((N, 1))
    B[n, 0] = 1.0
    return A, B


def dlqr(A, B, Q, R):
    P = sla.solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


# ------------------------------------------------------------------ engine parameter blocks
def _blank(m, name, u_max):
    nd = m["nd"]
    return dict(name=name, Ts=m["Ts"], nd=nd, u_max=float(u_max),
                estimator=dict(type="measured"),
                feedback=dict(Kx=[0.0, 0.0], Kh=[0.0] * nd, Kr=[0.0, 0.0], Ki=0.0, N=0.0, Kd=0.0),
                reference=dict(A=np.zeros((2, 2)).tolist(), B=[0.0, 0.0]),   # unused -> zero map
                integral=dict(limit=0.0),
                dob=dict(enabled=False, nd=max(nd, 1), q=dict(b=[0, 0, 0], a=[1, 0, 0]), qp=dict(b=[0, 0, 0], a=[1, 0, 0]),
                         d_max=0.0),
                match=dict(u_const=0.0, kv=0.0, r_offset=0.0))


def pd(m, kp, kd, u_max, name="pd"):
    """C0': the Isaac joint PD computed by the host at 500 Hz."""
    p = _blank(m, name, u_max)
    p["feedback"].update(Kx=[float(kp), float(kd)], N=float(kp))
    return p


def pd_predictor(p, m):
    """PD on the state predicted nd steps ahead (Smith predictor in state form, 12-18).
    Measured loop delay on IG12 is 5-7 steps (torque_mode_check 12-16 ms, minus its +2 ms read-after-send bias), where
    the plain Isaac PD is unstable (spectral radius 1.07-1.08). With x_{k+1} = Ad x_k + Bd u_{k-nd} the prediction is
        x_hat_{k+nd} = Ad^nd x_k + sum_j Ad^j Bd u_{k-1-j}      (j = 0..nd-1, all inputs already in the history h)
    and u = kp (r - q_hat) - kd qd_hat = N r - (K Ad^nd) x - sum_j (K Ad^j Bd) h_j, i.e. the engine's own Kx / Kh:
    the same Isaac gains, nominal response = Isaac PD response delayed by nd steps. No runtime (Python / C++) change."""
    Ad, Bd = discrete(m)
    nd = m["nd"]
    K = np.array(p["feedback"]["Kx"], float)
    q = copy.deepcopy(p)
    q["feedback"].update(Kx=(K @ np.linalg.matrix_power(Ad, nd)).tolist(),
                         Kh=[float(K @ np.linalg.matrix_power(Ad, j) @ Bd[:, 0]) for j in range(nd)])
    q["design"] = dict(q.get("design") or {}, predictor_steps=nd, isaac_Kx=K.tolist())
    return q


def pole_placement(m, poles_c, delay_poles, u_max, name="pp"):
    Ad, Bd = discrete(m)
    Az, Bz = delay_augmented(Ad, Bd, m["nd"])
    delay_poles = list(delay_poles)
    while len(delay_poles) < m["nd"]:                 # nd > listed poles (IG12 torque path 5-7 steps, 12-18)
        delay_poles.append(round(delay_poles[-1] + 0.01, 6))
    zp = list(np.exp(np.asarray(poles_c) * m["Ts"])) + list(delay_poles[: m["nd"]])
    K = ss.place_poles(Az, Bz, np.array(zp)).gain_matrix
    C = np.zeros((1, Az.shape[0]))
    C[0, 0] = 1.0
    Acl = Az - Bz @ K
    N = 1.0 / (C @ np.linalg.solve(np.eye(Az.shape[0]) - Acl, Bz)).item()
    p = _blank(m, name, u_max)
    p["feedback"].update(Kx=K[0, :2].tolist(), Kh=K[0, 2:].tolist(), N=N)
    p["design"] = dict(poles_z=[complex(z).real for z in zp], poles_s=list(map(float, np.real(poles_c))))
    return p


def observer_block(m, poles_c):
    """Current-form Luenberger observer on [q, qd]: x = x_bar + L (y - C x_bar)."""
    Ad, Bd = discrete(m)
    C = np.array([[1.0, 0.0]])
    zp = np.exp(np.asarray(poles_c) * m["Ts"])
    L = ss.place_poles(Ad.T, (C @ Ad).T, zp).gain_matrix.T
    return dict(type="observer", A=Ad.tolist(), B=Bd[:, 0].tolist(), C=[1.0, 0.0], L=L[:, 0].tolist())


def kalman_block(m, spec, include_backlash=None):
    """Steady-state current-form KF on [q, qd, d] (d = input-referred disturbance, random walk)."""
    Ad, Bd = discrete(m)
    Ts = m["Ts"]
    Ae = np.zeros((3, 3))
    Ae[:2, :2], Ae[:2, 2:3], Ae[2, 2] = Ad, Bd, 1.0
    Be = np.vstack([Bd, [[0.0]]])
    C = np.array([[1.0, 0.0, 0.0]])
    Qn = np.diag([spec["q_angle"], spec["q_velocity"], spec["q_disturbance"] * Ts])
    R = spec["r_encoder"]
    inc = spec.get("include_backlash", True) if include_backlash is None else include_backlash
    if inc:
        R += np.radians(spec["backlash_gap_deg"]) ** 2 / 12.0
    P = sla.solve_discrete_are(Ae.T, C.T, Qn, np.array([[R]]))     # a-priori covariance
    L = P @ C.T / (C @ P @ C.T + R).item()
    return dict(type="kalman", A=Ae.tolist(), B=Be[:, 0].tolist(), C=[1.0, 0.0, 0.0], L=L[:, 0].tolist(),
                R=float(R), Q=np.diag(Qn).tolist())


def lqr_tracking(m, axis_index, spec, u_max, name="lqr", r_scale=None):
    """Reference-model-following LQR with integral action.
    S = [x(2); h(nd); x_r(2); xi],  e = q - q_r,  ve = qd - qd_r,  xi' = xi + Ts e."""
    Ad, Bd = discrete(m)
    nd, Ts = m["nd"], m["Ts"]
    Az, Bz = delay_augmented(Ad, Bd, nd)
    Arc, Brc = ref.g_ref_ss(axis_index)
    Ar, Br = c2d(Arc, Brc, Ts)
    nz = Az.shape[0]
    N = nz + 3
    A = np.zeros((N, N))
    A[:nz, :nz] = Az
    A[nz:nz + 2, nz:nz + 2] = Ar
    A[N - 1, 0], A[N - 1, nz], A[N - 1, N - 1] = Ts, -Ts, 1.0
    B = np.zeros((N, 1))
    B[:nz] = Bz
    M = np.zeros((3, N))
    M[0, 0], M[0, nz] = 1.0, -1.0
    M[1, 1], M[1, nz + 1] = 1.0, -1.0
    M[2, N - 1] = 1.0
    e_max = np.radians(spec["e_max_deg"])
    w_i = 1.0 / (e_max * spec["integral_time"]) ** 2
    W = np.diag([1.0 / e_max ** 2, 1.0 / spec["v_max"] ** 2, w_i])
    Q = M.T @ W @ M + 1e-9 * np.eye(N)
    rs = spec.get("r_scale", 1.0) if r_scale is None else r_scale
    R = np.array([[rs / u_max ** 2]])
    K, P = dlqr(A, B, Q, R)
    p = _blank(m, name, u_max)
    p["feedback"].update(Kx=K[0, :2].tolist(), Kh=K[0, 2:nz].tolist(), Kr=K[0, nz:nz + 2].tolist(), Ki=float(K[0, N - 1]))
    p["reference"] = dict(A=Ar.tolist(), B=Br[:, 0].tolist())
    p["integral"] = dict(limit=float(spec["xi_limit"]))
    p["design"] = dict(Q_diag_error=W.diagonal().tolist(), R=float(R[0, 0]),
                       closed_loop_eig=np.sort(np.abs(np.linalg.eigvals(A - B @ K))).tolist()[-4:])
    return p


def lqr_auto(m, axis_index, spec, u_max, name="lqr"):
    """R selection rule (course item 4, 'justify Q and R'): Q from Bryson's rule on the tracking error; R is the
    smallest candidate whose closed loop stays stable over the delay / inertia uncertainty box."""
    from .analysis import robustness_map
    rs = spec.get("r_scale", 1.0)
    if rs != "auto":
        return lqr_tracking(m, axis_index, spec, u_max, name)
    box = dict(spec.get("robust_box", dict(J_scales=[0.7, 1.0, 1.3, 1.6], delays=[1, 2, 3, 4], margin=0.001)))
    if "delay_offsets" in box:                        # relative to the design delay (12-18: absolute 1-4 steps missed nd=6)
        box["delays"] = sorted({max(1, m["nd"] + int(o)) for o in box["delay_offsets"]})
    tried = []
    for r in spec.get("r_candidates", [1, 2, 3, 5, 10, 20, 50]):
        p = lqr_tracking(m, axis_index, spec, u_max, name, r_scale=r)
        worst = float(robustness_map(p, m, box["J_scales"], box["delays"])[:, 2].max())
        tried.append((r, worst))
        if worst < 1.0 - box["margin"]:
            p["design"].update(r_scale=r, worst_spectral_radius=worst, tried=tried, robust_box=box)
            return p
    raise RuntimeError(f"no robust LQR in candidates: {tried}")


def dob_block(Jn, Bn, kn, Ts, cutoff_hz, zeta, nd, d_max):
    w = 2 * np.pi * cutoff_hz
    den = [1.0, 2 * zeta * w, w * w]
    bq, aq, _ = ss.cont2discrete(([w * w], den), Ts, method="bilinear")
    bp, ap, _ = ss.cont2discrete(([w * w * Jn, w * w * Bn, w * w * kn], den), Ts, method="bilinear")
    return dict(enabled=True, nd=max(int(nd), 1), cutoff_hz=float(cutoff_hz), nominal=dict(J=Jn, B=Bn, k=kn),
                q=dict(b=np.ravel(bq).tolist(), a=np.ravel(aq).tolist()),
                qp=dict(b=np.ravel(bp).tolist(), a=np.ravel(ap).tolist()), d_max=float(d_max))


def with_dob(p, m, axis_index, spec, cutoff_hz=None, nominal=None):
    """DOB removes everything its nominal model does not explain. Matching rule (12-07): remove what Isaac does not
    have (real friction, and for the identified nominal nothing else), give back what Isaac also has:
      - foot gravity bias (the DOB would cancel it)            -> u_const = -bias
      - identified nominal keeps the real damping B (safety kd) -> kv = B_real - B_isaac
    Tracking bases (lqr) follow the Isaac reference instead, so they only carry r_offset."""
    q = dict(p)
    nominal = nominal or spec["nominal"]
    g = ref.g_ref_params(axis_index)
    if nominal == "isaac":
        Jn, Bn, kn = g["J"], g["B"], g["k"]
    else:
        Jn, Bn, kn = m["J"], m["B"], m["k"]
    mt = dict(p.get("match") or {})
    if not p["name"].startswith("lqr"):
        mt["u_const"] = -ref.g_ref_bias(axis_index)
        mt["kv"] = float(m["B"] - g["B"]) if nominal != "isaac" else 0.0
    elif mt.get("ff") is not None:
        # with the DOB the plant behaves like its nominal model (gravity bias included in d_hat): invert that one
        mt["ff"] = [float(Jn), float(Bn), float(kn), 0.0]
    q["match"] = mt
    fc = spec["default_cutoff_hz"] if cutoff_hz is None else cutoff_hz
    q["dob"] = dob_block(Jn, Bn, kn, m["Ts"], fc, spec["zeta"], m["nd"], spec["d_max"])
    q["name"] = f"{p['name']}+dob{'_isaac' if nominal == 'isaac' else ''}{int(round(fc))}"
    return q


# ------------------------------------------------------------------ full set
def design_all(model=None, design=None, ref_cfg=None):
    """All controllers of the experiment matrix, per axis. Returns {name: {pitch: params, roll: params}}."""
    model = model or load_model()
    D = design or load_yaml("design.yaml")
    R = ref_cfg or load_yaml("reference.yaml")
    out = {}

    def put(name, ax, p):
        out.setdefault(name, {})[ax] = p

    for i, ax in enumerate(AXES):
        m = axis_model(model, ax)
        umax = D["u_max"][i]
        poles = ref.g_ref_poles(i, R)
        p_pd = pd(m, R["kp"][i], R["kd"][i], umax, "pd")
        if m["nd"] >= D.get("pd_predictor", {}).get("from_delay_steps", 10 ** 6):
            p_pd = pd_predictor(p_pd, m)              # pd, pd+dob*, pd+fflog all inherit it (built from out["pd"])
        put("pd", ax, p_pd)
        put("pp", ax, pole_placement(m, poles, D["pole_placement"]["delay_state_poles"], umax, "pp"))
        obs = observer_block(m, poles * D["observer"]["speed_factor"])
        p = pole_placement(m, poles, D["pole_placement"]["delay_state_poles"], umax, "obs_pp")
        p["estimator"] = obs
        put("obs_pp", ax, p)
        lq = lqr_auto(m, i, D["lqr"], umax, "lqr")
        # Two-degree-of-freedom form (12-07): the reference model x_r reproduces Isaac (0.04 deg), but the LQR's own
        # Kr let q lag x_r by 0.4 deg even without friction. Feedback now acts on the error x - x_r (Kr = -Kx) and a
        # plant-inverse feedforward J qdd_r + B qd_r + k q_r + b drives the nominal plant along x_r. Kr does not
        # change the closed-loop poles (x_r is exogenous), so the robust R selection above still holds.
        lq["feedback"] = dict(lq["feedback"], Kr=[-v for v in lq["feedback"]["Kx"]])
        # Isaac's foot sags by bias/kp under gravity: shift the reference-model input so q_r sags the same way
        bias = ref.g_ref_bias(i, R)
        lq["match"] = dict(u_const=0.0, kv=0.0, r_offset=-bias / R["kp"][i], ff=[m["J"], m["B"], m["k"], bias])
        put("lqr", ax, lq)
        # LQG feeds the KF disturbance estimate back (Kd = 1): the stochastic counterpart of the DOB (12-07).
        # The KF disturbance already contains the gravity bias, so the feedforward leaves it out.
        fb_d = dict(lq["feedback"], Kd=1.0)
        mt_g = dict(lq["match"], ff=[m["J"], m["B"], m["k"], 0.0])
        lqg = dict(lq, name="lqg", estimator=kalman_block(m, D["kalman"]), feedback=fb_d, match=mt_g)
        put("lqg", ax, lqg)
        lqg_nb = dict(lq, name="lqg_noBL", estimator=kalman_block(m, D["kalman"], include_backlash=False), feedback=fb_d,
                      match=dict(mt_g))
        put("lqg_noBL", ax, lqg_nb)
        for base in ("pd", "lqr"):
            b = out[base][ax]
            for fc in D["dob"]["cutoff_hz"]:
                d = with_dob(b, m, i, D["dob"], fc, "identified")
                put(d["name"], ax, d)
            d = with_dob(b, m, i, D["dob"], D["dob"]["default_cutoff_hz"], "isaac")
            put(d["name"], ax, d)
        add_friction_ff(out, ax, m, lq, D.get("friction_ff"))
        # Log-estimated compensation (report sec. 7, 12-18): the Isaac PD stays as it is and only the difference
        # between the identified real ankle and Isaac is fed forward on the reference-model velocity,
        #   u = kp (r - q) - kd qd + (Fc_hat - Fc_I) tanh(qd_r / 0.02) + (B_hat - B_I) qd_r      (no feedback added)
        fc_i, b_i = float(R["static_friction"][i]), float(R["viscous_friction"][i])
        c = copy.deepcopy(out["pd"][ax])
        c["name"], c["reference"] = "pd+fflog", lq["reference"]
        c["match"] = dict(u_const=0.0, kv=0.0, r_offset=lq["match"]["r_offset"], ff=[0.0, m["B"] - b_i, 0.0, 0.0],
                          fc=max(m["coulomb"] - fc_i, 0.0), fc_eps=0.02)
        put("pd+fflog", ax, c)
    return out


def add_friction_ff(out, ax, m, lq, spec):
    """Coulomb feedforward on the desired velocity (MEC799 P2 Lec7 Fig. 3, 12-14). The desired velocity is the
    Isaac reference model's qd_r, so bases without a reference model (pd + dob) borrow the LQR's (same r_offset).
    Feedback (DOB, KF disturbance, integral) only reacts after friction has acted; the feedforward pushes ahead of
    each direction change. Friction is real-only (Isaac's is ~0), so the full model Coulomb is fed forward."""
    if not spec or not spec.get("scale"):
        return
    fc = float(spec["scale"]) * m["coulomb"]
    for name, axes in out.items():
        base = name.split("+")[0]
        if not (("+dob" in name and "dob" in spec["apply_to"]) or ("+" not in name and base in spec["apply_to"])):
            continue
        p = axes[ax]
        mt = dict(p.get("match") or {})
        if mt.get("ff") is None:                       # no reference tracking of its own (pd + dob)
            p["reference"] = lq["reference"]
            mt["r_offset"] = lq["match"]["r_offset"]
        mt["fc"], mt["fc_eps"] = fc, float(spec["eps"])
        p["match"] = mt


def sysid_pd(m_ref, kp=15.0, kd=2.0, u_max=20.0, nd=2, Ts=0.002):
    """Weak PD used while identifying (closed-loop identification, plan section 4)."""
    m = dict(J=m_ref.get("J", 0.09), B=0.0, k=0.0, nd=nd, Ts=Ts)
    return pd(m, kp, kd, u_max, "sysid_pd")
