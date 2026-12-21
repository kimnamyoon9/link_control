#!/usr/bin/env python3
"""One run of one controller (virtual plant or robot), with metrics and a figure.

  python scripts/run_experiment.py --controller pd+dob10 --pitch "step:amp_deg=5,period=4,cycles=2" --duration 9
  python scripts/run_experiment.py --controller lqr --pitch "chirp:amp_deg=5,f0=0.1,f1=5,T=30" --duration 30 --backend real
  python scripts/run_experiment.py --controller fw_torque_match --roll "step:amp_deg=5" --pitch hold
Controllers: fw_torque_match (C0, current deployment), sysid, and every name in config/gains/active.yaml.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from link_controller import RESULTS  # noqa: E402
from link_controller.experiment import CONDITIONS  # noqa: E402
from link_controller.metrics import axis_metrics, estimation_metrics  # noqa: E402
from link_controller.plots import run_figure  # noqa: E402
from link_controller.runner import load_gains, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", required=True)
    ap.add_argument("--pitch", default="step:amp_deg=5,period=4,cycles=2")
    ap.add_argument("--roll", default="hold")
    ap.add_argument("--duration", type=float, default=9.0)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--side", default="left")
    ap.add_argument("--condition", default="nominal", choices=list(CONDITIONS))
    ap.add_argument("--excitation", default=None)
    ap.add_argument("--exc-axis", choices=["pitch", "roll"], default="pitch")
    ap.add_argument("--disturbance", default=None, help='e.g. "dist:amp=3,t0=3,T=1"')
    ap.add_argument("--dist-axis", choices=["pitch", "roll"], default="pitch")
    ap.add_argument("--envelope", action="store_true", help="also compute the training-distribution band")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--domain", type=int, default=None)
    ap.add_argument("--namespace", default=None)
    a = ap.parse_args()
    C = CONDITIONS[a.condition]
    if a.backend == "sim":
        from link_controller.backends import SimBackend
        be = SimBackend(condition=C.get("plant", "nominal"), seed=a.seed, side=a.side)
    else:
        from link_controller.backends import DDSBackend
        be = DDSBackend(side=a.side, domain=a.domain, namespace=a.namespace)
        if C.get("prompt"):
            input(f"조건 '{a.condition}': {C['prompt']}. 준비되면 Enter ")
    G = None if a.controller in ("fw_torque_match", "sysid") else load_gains()
    try:
        L = run(be, a.controller, (a.pitch, a.roll), a.duration, excitation=a.excitation, exc_axis=0 if a.exc_axis == "pitch" else 1,
                disturbance=a.disturbance, dist_axis=0 if a.dist_axis == "pitch" else 1, jacobian=C.get("jacobian", "exact"),
                gains=G, tag=a.condition)
    finally:
        be.close()
    ax = 1 if a.pitch == "hold" else 0
    mt = axis_metrics(L, ax, envelope=100 if a.envelope else False)
    mt.update(estimation_metrics(L, ax))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in mt.items()}, indent=1))
    fig = os.path.join(RESULTS, "single", os.path.basename(L["path"]).replace(".npz", ".png"))
    run_figure(L, fig, axis=ax, envelope=a.envelope, title=f"{a.controller} | {a.backend} | {a.condition}")
    print("figure ->", fig)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)          # DDS teardown can hang (backends.DDSBackend.close)
