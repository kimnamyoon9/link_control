#!/usr/bin/env python3
"""Course item 3 (modelling and analysis) + closed-loop analysis of every designed controller.

  python scripts/analyze_model.py            # active gains / identified model if present
  python scripts/analyze_model.py --model model_identified_sim.yaml --gains sim --out analysis_sim
Writes results/analysis/analysis.md (+ figures): reference model, open-loop poles and ranks, Lyapunov,
LaSalle dead-band (Isaac vs identified Coulomb), J_a over the range, closed-loop spectral radius and dominant
poles of every controller, robustness maps (inertia x delay) and the DOB cut-off sweep.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from link_controller import AXES, RESULTS, load_model, load_yaml  # noqa: E402
from link_controller import reference as ref  # noqa: E402
from link_controller.analysis import closed_loop_report, lasalle_deadband_deg, open_loop, robustness_map  # noqa: E402
from link_controller.design import axis_model  # noqa: E402
from link_controller.kinematics import AnkleLinkage  # noqa: E402
from link_controller.runner import load_gains  # noqa: E402


def fmt_c(z):
    z = complex(z)
    return f"{z.real:.1f}" if abs(z.imag) < 1e-6 else f"{z.real:.1f}{z.imag:+.1f}j"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model yaml in config/ (default: load_model())")
    ap.add_argument("--gains", default="active")
    ap.add_argument("--out", default="analysis", help="subdirectory of results/")
    a = ap.parse_args()
    out = os.path.join(RESULTS, a.out)
    os.makedirs(out, exist_ok=True)
    model = load_yaml(a.model) if a.model else load_model()
    G = load_gains(a.gains)
    R = load_yaml("reference.yaml")
    L = [f"# Model and closed-loop analysis\n\nmodel: `{model.get('source')}`, Ts = {model['Ts']} s\n"]
    L.append("## Isaac Lab reference (target)\n")
    L.append("| axis | J | kp | kd | poles [rad/s] | zeta | dead-band F/kp Isaac [deg] |\n|---|---|---|---|---|---|---|")
    for ax, s in ref.summary().items():
        L.append(f"| {ax} | {s['J']:.4f} | {s['kp']:.2f} | {s['kd']:.2f} | {', '.join(f'{p:.2f}' for p in s['poles'])} | "
                 f"{s['zeta']:.2f} | {s['deadband_isaac_deg']:.2f} |")
    L.append("\n## Identified model, open loop\n")
    L.append("| axis | J | B | k | delay | Coulomb | poles s | ctrb / obsv rank | delay-aug ctrb / obsv | dist-aug obsv |"
             " cond(ctrb) | Lyapunov (open loop) |\n|" + "---|" * 11)
    for i, ax in enumerate(AXES):
        m = axis_model(model, ax)
        o = open_loop(m)
        ly = "P>0 (stable)" if "lyap_open_P" in o else "n/a (pole at/near 0)"
        L.append(f"| {ax} | {m['J']:.4f} | {m['B']:.3f} | {m['k']:.3f} | {m['nd']} x {m['Ts'] * 1e3:.0f} ms | {m['coulomb']:.2f} | "
                 f"{', '.join(fmt_c(p) for p in o['poles_s'])} | {o['rank_ctrb']} / {o['rank_obsv']} | "
                 f"{o['rank_ctrb_delay']} / {o['rank_obsv_delay']} of {o['n_delay']} | {o['rank_obsv_dist']} of 3 | "
                 f"{o['cond_ctrb']:.1f} | {ly} |")
    L.append("\n## LaSalle dead-band of PD + Coulomb friction (|e| <= Fc / kp)\n")
    L.append("| axis | kp | Isaac Fc | Isaac band [deg] | identified Fc | real band [deg] |\n|---|---|---|---|---|---|")
    for i, ax in enumerate(AXES):
        m = axis_model(model, ax)
        L.append(f"| {ax} | {R['kp'][i]:.1f} | {R['static_friction'][i]} | {lasalle_deadband_deg(R['static_friction'][i], R['kp'][i]):.2f} | "
                 f"{m['coulomb']:.2f} | {lasalle_deadband_deg(m['coulomb'], R['kp'][i]):.2f} |")
    kin = AnkleLinkage("left")
    T = kin.jacobian_table()
    L.append("\n## Linkage Jacobian over the range (pitch -35..35, roll -18..18 deg)\n")
    names = ["J11", "J12", "J21", "J22", "det", "cond"]
    L.append("| entry | min | max | at zero |\n|---|---|---|---|")
    J0 = kin.jacobian(np.zeros(2))
    zero = list(J0.ravel()) + [np.linalg.det(J0), np.linalg.cond(J0)]
    for k, n in enumerate(names):
        L.append(f"| {n} | {T[:, 2 + k].min():.4f} | {T[:, 2 + k].max():.4f} | {zero[k]:.4f} |")
    L.append("\n## Closed loop with the nominal model (all controllers)\n")
    L.append("| controller | axis | spectral radius | stable | dominant poles s [rad/s] | Lyapunov P eig min / max |\n|---|---|---|---|---|---|")
    for name in sorted(G["controllers"]):
        for ax in AXES:
            m = axis_model(model, ax)
            r = closed_loop_report(G["controllers"][name][ax], m)
            ly = f"{r['lyap_P_min_eig']:.2g} / {r['lyap_P_max_eig']:.2g}" if r["stable"] else "-"
            L.append(f"| {name} | {ax} | {r['spectral_radius']:.4f} | {'yes' if r['stable'] else 'NO'} | "
                     f"{', '.join(fmt_c(z) for z in r['dominant_s'][:3])} | {ly} |")
    L.append("\n## Robustness: spectral radius when the plant differs from the design model (pitch)\n")
    Js, ds = (0.7, 1.0, 1.3, 1.6), (1, 2, 3, 4)
    L.append("| controller | " + " | ".join(f"J x{j} d{d}" for j in Js for d in ds) + " |\n|" + "---|" * (1 + len(Js) * len(ds)))
    m = axis_model(model, "pitch")
    for name in ["pd", "pp", "lqr", "lqg", "pd+dob5", "pd+dob10", "pd+dob20", "pd+dob40", "lqr+dob10", "pd+dob_isaac10"]:
        if name not in G["controllers"]:
            continue
        rm = robustness_map(G["controllers"][name]["pitch"], m, Js, ds)
        L.append(f"| {name} | " + " | ".join(("**" if v >= 1 else "") + f"{v:.3f}" + ("**" if v >= 1 else "") for v in rm[:, 2]) + " |")
    L.append("\nbold = unstable (spectral radius >= 1).")
    p = os.path.join(out, "analysis.md")
    open(p, "w").write("\n".join(L) + "\n")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
