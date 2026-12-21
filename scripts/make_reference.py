#!/usr/bin/env python3
"""Isaac Lab reference (target behaviour): nominal response and training-distribution band for the standard
commands, plus the linear G_ref summary.  -> results/reference/

  python scripts/make_reference.py [--samples 300]
Check against an Isaac Lab bench recording (docs/TODO.md, step T2):
  python scripts/make_reference.py --isaac-log <npz with t, q_des, q for one axis> --axis pitch
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from link_controller import AXES, RESULTS  # noqa: E402
from link_controller import reference as ref  # noqa: E402
from link_controller import signals as S  # noqa: E402
from link_controller.runner import policy_hold  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--isaac-log", default=None)
    ap.add_argument("--axis", default="pitch")
    a = ap.parse_args()
    out = os.path.join(RESULTS, "reference")
    os.makedirs(out, exist_ok=True)
    summ = ref.summary()
    json.dump(summ, open(os.path.join(out, "g_ref.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    if a.isaac_log:
        d = np.load(a.isaac_log)
        i = AXES.index(a.axis)
        t, qn, _, _ = ref.nominal(d["t"], d["q_des"], i, d["q"][0])
        err = np.degrees(np.interp(d["t"], t, qn) - d["q"])
        print(f"replica vs Isaac Lab bench: RMS {np.sqrt(np.mean(err ** 2)):.3f} deg, max {np.abs(err).max():.3f} deg "
              f"(target < 0.05 deg RMS; otherwise fix config/reference.yaml, e.g. dynamic_friction)")
        return
    sigs = {"step": ("step:amp_deg=5,period=4,cycles=2", 9.0), "chirp": ("chirp:amp_deg=5,f0=0.1,f1=5,T=30", 30.0),
            "policy": ("replay:path=data/policy_left_ankle.npz,column=pitch,scale=0.7", 40.0)}
    for name, (spec, T) in sigs.items():
        fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        for i, ax in enumerate(AXES):
            t = np.arange(0, T, 0.002)
            spec_i = spec.replace("column=pitch", f"column={ax}")
            r = policy_hold(t, S.reference(spec_i, t))
            tn, qn, _, _ = ref.nominal(t, r, i)
            te, lo, hi, _ = ref.envelope(t, r, i, samples=a.samples)
            axs[i].fill_between(te, np.degrees(lo), np.degrees(hi), color="C2", alpha=0.25, label="training DR range")
            axs[i].plot(t, np.degrees(r), "k--", lw=0.8, label="q_des (50 Hz)")
            axs[i].plot(tn, np.degrees(qn), "C2", lw=1.2, label="Isaac nominal")
            axs[i].set_ylabel(f"{ax} [deg]")
            print(f"{name:7s} {ax:5s}: band width median {np.degrees(np.median(hi - lo)):.2f} deg, "
                  f"nominal tracking RMS {np.degrees(np.sqrt(np.mean((np.interp(t, tn, qn) - r) ** 2))):.2f} deg")
        axs[0].legend(fontsize=7)
        axs[1].set_xlabel("t [s]")
        fig.suptitle(f"Isaac Lab ankle reference: {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"reference_{name}.png"))
        plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
