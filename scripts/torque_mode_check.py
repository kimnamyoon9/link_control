#!/usr/bin/env python3
"""P0: does the drive apply LowCmd.tau in MS mode?  (never used before: every robot log so far has tau = 0)

  python scripts/torque_mode_check.py --backend sim            # what a correct result looks like
  python scripts/torque_mode_check.py --backend real --dry-run # read-only: state, FK, J_a, temperatures
  python scripts/torque_mode_check.py --backend real           # the test (robot hanging, foot free)

Sequence on the chosen ankle (other joints hold their pose):
  1. hold the start pose with the hold PD for 3 s
  2. torque mode (kp = 0, kd = safety_kd) with a small joint-space PD around the start pose (kp 30, kd 2)
     plus joint torque steps on one axis: +0.5, -0.5, +1, -1, +2, -2, +3, -3 Nm, 1 s each
  3. hold again.  Abort to hold if |q - q0| > 8 deg or any safety condition of runner.py trips.
Reports per step: commanded vs measured motor torque (tau_est), gain, delay (cross-correlation), and whether the
joint moved in the commanded direction.  PASS = gain 0.7-1.3 and correct direction on every step >= 1 Nm.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from link_controller import LOGS, load_yaml  # noqa: E402
from link_controller.kinematics import AnkleLinkage  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--side", default="left")
    ap.add_argument("--axis", choices=["pitch", "roll"], default="pitch")
    ap.add_argument("--steps", default="0.5,-0.5,1,-1,2,-2,3,-3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--domain", type=int, default=None)
    ap.add_argument("--namespace", default=None)
    a = ap.parse_args()
    R = load_yaml("robot.yaml")
    sf = R["safety"]
    kin = AnkleLinkage(a.side)
    if a.backend == "sim":
        from link_controller.backends import SimBackend
        be = SimBackend(side=a.side)
    else:
        from link_controller.backends import DDSBackend
        be = DDSBackend(side=a.side, dry_run=a.dry_run, domain=a.domain, namespace=a.namespace)
    be.start(np.zeros(2))
    m = be.read()
    q0, qd0, J = kin.state(m["theta"], m["thetadot"])
    print(f"motors {np.degrees(m['theta']).round(2)} deg -> joint pitch/roll {np.degrees(q0).round(2)} deg")
    print(f"J_a =\n{np.round(J, 4)}  det {np.linalg.det(J):.3f}   temp {m['temp']}  state age {m['age'] * 1e3:.1f} ms")
    if a.dry_run:
        be.close()
        return
    if a.backend == "real" and input("로봇이 매달려 있고 발이 자유로운가? 시작하려면 yes 입력: ").strip() != "yes":
        be.close()
        return
    ax = 0 if a.axis == "pitch" else 1
    steps = [float(x) for x in a.steps.split(",")]
    Ts = 0.002
    th_hold = m["theta"].copy()
    kp_h, kd_h = (be.hold_gains() if hasattr(be, "hold_gains") else (np.full(2, 300.0), np.full(2, 2.5)))
    log = dict(t=[], phase=[], tau_cmd=[], tau_est=[], q=[], step=[])
    seq = [("hold", 3.0, 0.0)] + [("torque", 1.0, s) for s in steps] + [("hold", 2.0, 0.0)]
    t0 = time.monotonic()
    tt = 0.0
    abort = None
    for phase, T, s in seq:
        n = int(T / Ts)
        for k in range(n):
            if be.realtime:                       # sleep, never spin: a busy loop holds the GIL and starves the DDS callback
                while (dtw := t0 + tt - time.monotonic()) > 0:
                    time.sleep(min(dtw, 0.0005))
            m = be.read()
            q, qd, J = kin.state(m["theta"], m["thetadot"])
            if phase == "hold" and not abort:
                q0 = q.copy()                       # reference pose = where the hold actually settled
            if phase == "hold" or abort:
                cmd = dict(q=th_hold, dq=np.zeros(2), kp=kp_h, kd=kd_h, tau=np.zeros(2))
                tau_m = kp_h * (th_hold - m["theta"]) - kd_h * m["thetadot"]
            else:
                tau_j = 30.0 * (q0 - q) - 2.0 * qd
                tau_j[ax] += s
                tau_m = np.clip(np.linalg.solve(J.T, tau_j), -sf["torque_fraction"] * sf["motor_torque_limit"],
                                sf["torque_fraction"] * sf["motor_torque_limit"])
                cmd = dict(q=m["theta"].copy(), dq=np.zeros(2), kp=np.zeros(2), kd=np.full(2, sf["safety_kd"]), tau=tau_m)
                if np.degrees(np.abs(q - q0).max()) > 8.0 or m["age"] > sf.get("stale_abort_s", sf["stale_state_s"]):
                    abort = f"|q-q0| {np.degrees(np.abs(q - q0).max()):.1f} deg / age {m['age'] * 1e3:.0f} ms"
                    th_hold = m["theta"].copy()
                    print("ABORT ->", abort)
            be.send(cmd)
            log["t"].append(tt); log["phase"].append(phase); log["tau_cmd"].append(tau_m); log["tau_est"].append(m["tau_est"])
            log["q"].append(q); log["step"].append(s)
            tt += Ts
    L = {k: np.array(v) for k, v in log.items()}
    os.makedirs(LOGS, exist_ok=True)
    path = os.path.join(LOGS, f"torque_mode_check_{a.backend}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
    np.savez(path, **L)
    print(f"\nlog -> {path}\n step[Nm] | motor tau cmd (mean) | tau_est (mean) | gain | joint move [deg] | direction")
    ok = True
    for s in steps:
        sel = (L["step"] == s) & (L["phase"] == "torque")
        if not sel.any():
            continue
        idx = np.where(sel)[0]
        mid = idx[len(idx) // 4:]
        c, e = L["tau_cmd"][mid].mean(0), L["tau_est"][mid].mean(0)
        g = float(np.dot(c, e) / max(np.dot(c, c), 1e-9))
        dq = np.degrees(L["q"][idx[-1], ax] - L["q"][idx[0] - 1, ax])
        good = np.sign(dq) == np.sign(s) or abs(s) < 1.0
        ok &= bool(good) and (abs(s) < 1.0 or 0.7 <= g <= 1.3)
        print(f" {s:+5.1f}    | {np.round(c, 2)} | {np.round(e, 2)} | {g:4.2f} | {dq:+6.2f} | {'ok' if good else 'WRONG'}")
    sel = L["phase"] == "torque"
    if sel.sum() > 100:
        c = L["tau_cmd"][sel, 0] - L["tau_cmd"][sel, 0].mean()
        e = L["tau_est"][sel, 0] - L["tau_est"][sel, 0].mean()
        xc = np.correlate(e, c, "full")[len(c) - 1:len(c) + 25]
        print(f"tau_est lag behind command: {int(np.argmax(xc)) * Ts * 1e3:.0f} ms (cross-correlation)")
    print("RESULT:", "PASS (torque mode usable, Plan A)" if ok and not abort else "FAIL -> check the log; Plan B = position-command input")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)          # DDS teardown can hang (backends.DDSBackend.close)
