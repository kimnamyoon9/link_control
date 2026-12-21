#!/usr/bin/env python3
"""Parameter identification from the hanging-robot player logs (hangman/real/hang_play.py, MS position mode).

  python scripts/hang_ident.py --h1 H1.npz --h2 H2.npz --h3 H3.npz --tri-pitch P.npz --tri-roll R.npz [--side left]
                               [--tag real] [--write-model]

Inputs are the raw player logs (logs/hangman/hang_*_<traj>_q_cmd_s1.npz). Any subset works:
  H1 (pitch sine sweep) + H3 (multisine)  -> pitch J, B, k, delay, Coulomb (FRF + time-domain M1-M3, validated on H3)
  H2 (roll sine sweep)  + H3              -> roll  J, B, k, delay, Coulomb
  triangle (constant-velocity passes)     -> Coulomb + viscous per axis: F = (tau+ - tau-)/2 per position bin and
                                             speed level, then a line over the speed levels
Conversion: motor angles/velocities (slots 7,8 left, 13,14 right) -> joint (pitch, roll) by the exact FK and
qd = J_a^-1 thd; measured motor torque (tau_est) -> joint torque tau_j = J_a^T tau_m; the commanded motor angles
-> commanded joint angles, used as the instrument for the FRF (the command is independent of the noise).
Outputs: results/hang_ident/<tag>/{ident_<axis>.json, friction.json, summary.md, bode_<axis>.png, val_<axis>.png}
and, with --write-model, config/model_identified.yaml (existing file is backed up first).
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from link_controller import CONFIG, RESULTS, load_model, save_yaml  # noqa: E402
from link_controller.kinematics import AnkleLinkage  # noqa: E402
from link_controller.plots import bode_figure, validation_figure  # noqa: E402
from link_controller.sysid import friction_fit, friction_passes, identify, simulate_segments  # noqa: E402

SLOTS = {"left": (7, 8), "right": (13, 14)}
AXES = ("pitch", "roll")


# ---------------------------------------------------------------- log -> joint-space identification record
def convert(path, side="left", phase="play"):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    m = d["phase"] == phase if "phase" in d.files else np.ones(len(d["t_wall"]), bool)
    i0, i1 = SLOTS[side]
    th, thd, tau, thc = (d[k][m][:, [i0, i1]] for k in ("q", "dq", "tau", "q_cmd"))
    t = d["t_traj"][m] if "t_traj" in d.files else d["t_wall"][m] - d["t_wall"][m][0]
    kin = AnkleLinkage(side)
    n = len(t)
    q, qd, tj, qc = (np.zeros((n, 2)) for _ in range(4))
    g = gc = np.zeros(2)
    for k in range(n):
        qk = kin.joint_from_motor(th[k], g)
        J = kin.jacobian(qk, th[k])
        q[k], qd[k], tj[k] = qk, np.linalg.solve(J, thd[k]), J.T @ tau[k]
        g = qk
        qc[k] = gc = kin.joint_from_motor(thc[k], gc)
    t = t - t[0]
    return dict(t=t[:, None], q=q, qd=qd, tau_j=tj, exc=qc - qc.mean(0), q_cmd=qc,
                meta=dict(source=os.path.basename(path), side=side, traj=meta.get("traj", "")))


def centered(L):
    """Remove the per-log means of q and tau_j: the constant foot-gravity bias b (J q'' + B q' + k q + b + F_c sgn q'
    = tau) then drops out exactly, since the means of q'', q' and the symmetric friction are ~0 over a log."""
    C = dict(L)
    C["q_mean"], C["tau_mean"] = L["q"].mean(0), L["tau_j"].mean(0)
    C["q"], C["tau_j"] = L["q"] - C["q_mean"], L["tau_j"] - C["tau_mean"]
    return C


# ---------------------------------------------------------------- triangle -> friction
def speed_levels(L, axis, min_frac=0.03):
    """Plateaus of the commanded joint speed (constant-velocity cruises)."""
    t = L["t"][:, 0]
    vc = np.gradient(L["q_cmd"][:, axis], t)
    ac = np.gradient(vc, t)
    cruise = (np.abs(vc) > 0.03) & (np.abs(ac) < 0.5)
    sp = np.round(np.abs(vc[cruise]), 2)
    vals, cnt = np.unique(sp, return_counts=True)
    levels = []
    for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1]):
        if c < min_frac * cruise.sum():
            continue
        if all(abs(v - u) > 0.25 * u for u in levels):
            levels.append(float(v))
    return sorted(levels), vc, cruise


def friction_from_triangle(L, axis):
    levels, vc, cruise = speed_levels(L, axis)
    pts, per = [], []
    for v in levels:
        sel = cruise & (np.abs(np.abs(vc) - v) < 0.2 * v)
        sub = {k: L[k][sel] for k in ("q", "qd", "tau_j")}
        try:
            r = friction_passes(sub, axis, v_min=0.6 * v, v_max=1.4 * v, n_bins=12)
        except (IndexError, ValueError):
            continue
        pts.append((r["mean_speed"], r["coulomb_plus_viscous"]))
        per.append(dict(cmd_speed=v, mean_speed=r["mean_speed"], F=r["coulomb_plus_viscous"], n_bins=len(r["per_bin"])))
    # gravity: g = (tau+ + tau-)/2 per position bin (friction and inertia cancel) -> g = k q + b
    sel = cruise & (np.abs(L["qd"][:, axis]) > 0.03)
    q, qd, tau = L["q"][sel, axis], L["qd"][sel, axis], L["tau_j"][sel, axis]
    edges = np.linspace(np.percentile(q, 5), np.percentile(q, 95), 25)
    gq, gg = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (q >= lo) & (q < hi)
        tp, tm = tau[b & (qd > 0)], tau[b & (qd < 0)]
        if len(tp) > 5 and len(tm) > 5:
            gq.append((lo + hi) / 2)
            gg.append((tp.mean() + tm.mean()) / 2)
    out = dict(levels=per)
    if len(gq) >= 3:
        kg, bg = np.polyfit(gq, gg, 1)
        out.update(gravity_k=float(kg), gravity_bias=float(bg), gravity_bins=[[float(x), float(y)] for x, y in zip(gq, gg)])
    if len(pts) >= 2:
        out.update(friction_fit(pts))
    elif pts:
        out.update(coulomb_plus_viscous=pts[0][1], speed=pts[0][0])
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("h1", "h2", "h3", "tri-pitch", "tri-roll"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--side", default="left", choices=list(SLOTS))
    ap.add_argument("--tag", default="real")
    ap.add_argument("--delay-ms", type=float, default=None, help="torque-path delay from torque_mode_check [ms]")
    ap.add_argument("--write-model", action="store_true", help="write config/model_identified.yaml (backs up the old one)")
    a = ap.parse_args()
    out = os.path.join(RESULTS, "hang_ident", a.tag)
    os.makedirs(out, exist_ok=True)
    cache = {}

    def get(p):
        if p not in cache:
            cf = os.path.join(out, "conv_" + os.path.basename(p))
            if os.path.exists(cf) and os.path.getmtime(cf) > os.path.getmtime(p):
                d = np.load(cf, allow_pickle=True)
                cache[p] = {k: d[k] for k in d.files}
                cache[p]["meta"] = json.loads(str(cache[p]["meta"]))
            else:
                t0 = time.time()
                cache[p] = convert(p, a.side)
                np.savez_compressed(cf, **{k: (json.dumps(v) if k == "meta" else v) for k, v in cache[p].items()})
                print(f"  converted {os.path.basename(p)}: {len(cache[p]['t'])} samples, {time.time() - t0:.1f}s")
        return cache[p]

    prior = load_model(prefer_identified=False)
    model = dict(source=f"identified from hanging logs ({a.tag}, {a.side} ankle)", Ts=0.002, axes={})
    lines = [f"# hanging-log identification ({a.tag}, {a.side} ankle)", ""]
    fr = {}
    for ax_i, ax in enumerate(AXES):
        tri = getattr(a, f"tri_{ax}")
        if tri:
            fr[ax] = friction_from_triangle(get(tri), ax_i)
            lv = ", ".join(f"{x['mean_speed']:.2f} rad/s: {x['F']:.3f}" for x in fr[ax]["levels"])
            fit = (f"Coulomb {fr[ax]['coulomb']:.3f} Nm, viscous {fr[ax]['viscous']:.3f} Nm s/rad" if "coulomb" in fr[ax]
                   else "single level only")
            grav = (f"k {fr[ax]['gravity_k']:.3f} Nm/rad, bias {fr[ax]['gravity_bias']:.3f} Nm" if "gravity_k" in fr[ax] else "n/a")
            lines += [f"## {ax} friction and gravity (triangle)", f"- friction levels (speed: F [Nm]): {lv}", f"- friction fit: {fit}",
                      f"- gravity (tau+ + tau-)/2 = k q + b: {grav}", ""]
    if fr:
        json.dump(fr, open(os.path.join(out, "friction.json"), "w"), indent=1)
    for ax_i, ax in enumerate(AXES):
        est = a.h1 if ax == "pitch" else a.h2
        p0 = dict(prior["axes"][ax])
        if est and a.h3:
            L_est, L_val = centered(get(est)), centered(get(a.h3))
            init = dict(J=p0["J"], B=p0["B"], k=p0["k"], tau=p0.get("delay_steps", 2) * 0.002, Fc=p0.get("coulomb", 1.0))
            res = identify(L_est, L_val, ax_i, init)
            cand = {k: v for k, v in res["models"].items() if "time" in k}
            best = max(cand, key=lambda k: np.nan_to_num(cand[k]["fit_val"], nan=-1e9))
            res["selected"] = best
            json.dump(res, open(os.path.join(out, f"ident_{ax}.json"), "w"), indent=1, default=float)
            p = cand[best]["params"]
            m3 = res["models"]["M3 time"]["params"]
            bode_figure(res, os.path.join(out, f"bode_{ax}.png"), ax)
            Y, M = simulate_segments(p, L_val, ax_i, coulomb=("M3" in best))
            validation_figure(Y, M, 0.002, os.path.join(out, f"val_{ax}.png"), f"{ax}: {best} on H3 (validation)")
            ent = dict(J=float(p["J"]), B=float(p["B"]), k=float(p["k"]), delay_steps=int(max(1, round(p.get("tau", 0) / 0.002))),
                       coulomb=float(m3.get("Fc", 0.0)), selected=best, fit_val=float(cand[best]["fit_val"]))
            Jf = float(res["models"]["M1 freq"]["params"]["J"])
            ent["J_sine_frf"] = Jf
            sine_time = {k2: ent[k2] for k2 in ("J", "B", "k", "delay_steps", "coulomb", "fit_val")}
            # design model = J from the sine-sweep FRF (inertia dominates 1-20 Hz), friction / gravity from the
            # triangle passes (exact cancellations). The time-domain sine fit is kept for reference: with ~1.3 Nm of
            # friction its k and B soak up stick phases. Delay: from torque_mode_check (position-mode logs carry none).
            comb = dict(J=Jf, B=float(p0.get("B", 0.0)), k=float(p0.get("k", 0.0)), delay_steps=int(p0.get("delay_steps", 2)),
                        coulomb=ent["coulomb"], selected="J: sine FRF, friction/gravity: triangle", sine_time=sine_time)
            if ax in fr and "coulomb" in fr[ax]:
                # B = measured viscous + the safety motor damping sent with every torque command (robot.yaml safety_kd,
                # J_a^T kd J_a at the zero pose = 0.82 / 0.68), same convention as model_measured.yaml. Without it the
                # design model has B = 0 while robot and virtual plant both carry ~0.8 Nm s/rad, and at the measured
                # 6-step delay the robust LQR selection finds no candidate (12-18).
                from link_controller import load_yaml
                kd = float(load_yaml("robot.yaml")["safety"]["safety_kd"])
                J0 = AnkleLinkage(a.side).jacobian(np.zeros(2))
                b_safety = float((J0.T @ (kd * np.eye(2)) @ J0)[ax_i, ax_i])
                comb["coulomb"], comb["B"] = float(fr[ax]["coulomb"]), float(max(fr[ax]["viscous"], 0.0)) + b_safety
                comb["B_safety"] = b_safety
            if ax in fr and "gravity_k" in fr[ax]:
                comb["k"], comb["gravity_bias"] = float(max(fr[ax]["gravity_k"], 0.0)), float(fr[ax]["gravity_bias"])
            if a.delay_ms is not None:
                comb["delay_steps"] = int(max(1, round(a.delay_ms / 2.0)))
            model["axes"][ax] = comb
            lines += [f"## {ax} design model", f"- J {comb['J']:.4f} (sine FRF), B {comb['B']:.3f} (incl. safety kd {comb.get('B_safety', 0.0):.3f}), k {comb['k']:.3f}, "
                      f"Fc {comb['coulomb']:.3f}, delay {comb['delay_steps']} steps "
                      f"({'torque_mode_check' if a.delay_ms is not None else 'prior: pass --delay-ms from torque_mode_check'})", ""]
            lines += [f"## {ax} model (sine sweep, validated on H3)", "| model | J | B | k | delay [ms] | Fc | fit_val [%] |",
                      "|---|---|---|---|---|---|---|"]
            for name, mm in res["models"].items():
                q = mm["params"]
                lines.append(f"| {name}{' (selected)' if name == best else ''} | {q['J']:.4f} | {q['B']:.3f} | {q['k']:.3f} | "
                             f"{1e3 * q.get('tau', 0):.1f} | {q.get('Fc', float('nan')):.3f} | {mm['fit_val']:.1f} |")
            lines.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.write_model and model["axes"]:
        dst = os.path.join(CONFIG, "model_identified.yaml")
        if os.path.exists(dst):
            bk = dst.replace(".yaml", time.strftime("_backup_%Y%m%d_%H%M%S.yaml"))
            shutil.copy(dst, bk)
            print("backup:", bk)
        for ax in AXES:
            model["axes"].setdefault(ax, dict(prior["axes"][ax]))
        save_yaml(dst, model)
        print("->", dst)
    print("->", out)


if __name__ == "__main__":
    main()
