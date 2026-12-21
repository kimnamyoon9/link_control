#!/usr/bin/env python3
"""Design every controller from the model and write config/gains/<tag>.yaml (+ active.yaml).

  python scripts/make_gains.py                 # identified model if present, else prior
  python scripts/make_gains.py --prior         # force the prior model
  python scripts/make_gains.py --Ts 0.00333    # re-discretise for a 300 Hz loop
The same file is read by the Python runner and the C++ AxisEngine.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from link_controller import CONFIG, load_model, load_yaml, save_yaml  # noqa: E402
from link_controller.design import design_all  # noqa: E402


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prior", action="store_true")
    ap.add_argument("--Ts", type=float, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--model", default=None, help="model yaml in config/ (default: identified if present, else prior)")
    ap.add_argument("--no-activate", action="store_true", help="do not overwrite gains/active.yaml")
    a = ap.parse_args()
    model = load_yaml(a.model) if a.model else load_model(prefer_identified=not a.prior)
    D = load_yaml("design.yaml")
    if a.Ts:
        model = dict(model, Ts=a.Ts)
        D = dict(D, Ts=a.Ts)
    C = design_all(model, D)
    tag = a.tag or ("prior" if "prior" in str(model.get("source", "")) else "identified")
    out = dict(meta=dict(model_source=model.get("source"), Ts=model["Ts"], model_axes=model["axes"],
                         design=D, controllers=sorted(C)), controllers=C)
    out = clean(out)
    p = save_yaml(os.path.join(CONFIG, "gains", f"{tag}.yaml"), out)
    if not a.no_activate and tag != "sim":
        save_yaml(os.path.join(CONFIG, "gains", "active.yaml"), out)
    print(f"{len(C)} controllers -> {p}" + ("" if (a.no_activate or tag == "sim") else " (and gains/active.yaml)"))
    for name in ("pd", "pp", "lqr", "lqg"):
        for ax in ("pitch", "roll"):
            f = C[name][ax]["feedback"]
            print(f"  {name:6s} {ax:5s} Kx={np.round(f['Kx'], 2)} Kh={np.round(f['Kh'], 3)} Kr={np.round(f['Kr'], 2)} "
                  f"Ki={f['Ki']:.1f} N={f['N']:.2f}")


if __name__ == "__main__":
    main()
