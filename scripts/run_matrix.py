#!/usr/bin/env python3
"""Run an experiment matrix on the virtual plant (parallel) or on the robot (sequential, confirmed per run).

  python scripts/run_matrix.py experiments/core.yaml                 # virtual plant, all CPU cores
  python scripts/run_matrix.py experiments/core.yaml --backend real  # robot: Enter before each run, q to skip
  python scripts/run_matrix.py experiments/core.yaml --only lqr,pd+dob10 --reps 1
Outputs: logs/<date>/*.npz, results/<matrix>/<backend>/{runs.csv, summary.md, bar_*.png, figs/}
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from link_controller import ROOT  # noqa: E402
from link_controller.experiment import expand, results_dir, run_job, summarize  # noqa: E402


def _sim_worker(args):
    job, env, figs, tag = args
    try:
        return run_job(job, "sim", envelope_samples=env, fig_dir=figs, gains_tag=tag)
    except Exception as e:  # keep the matrix going
        return dict(controller=job["controller"], signal=job["label"], condition=job["condition"], rep=job["rep"],
                    aborted=f"exception: {e!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matrix")
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--side", default="left")
    ap.add_argument("--only", default=None, help="comma-separated controllers")
    ap.add_argument("--conditions", default=None, help="comma-separated conditions")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--rest", type=float, default=5.0, help="real: pause between runs [s]")
    ap.add_argument("--yes", action="store_true", help="real: do not wait for Enter")
    ap.add_argument("--dry", action="store_true", help="list the jobs only")
    ap.add_argument("--gains", default="active", help="config/gains/<tag>.yaml (sim pipeline: sim)")
    ap.add_argument("--domain", type=int, default=None)
    ap.add_argument("--namespace", default=None)
    a = ap.parse_args()
    path = a.matrix if os.path.isabs(a.matrix) else os.path.join(ROOT, a.matrix)
    M, jobs = expand(path)
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["controller"] in keep]
    if a.conditions:
        keep = set(a.conditions.split(","))
        jobs = [j for j in jobs if j["condition"] in keep]
    if a.reps is not None:
        jobs = [j for j in jobs if j["rep"] < a.reps]
    env = int(M.get("envelope_samples", 0))
    out = results_dir(M["name"], a.backend)
    figs = os.path.join(out, "figs")
    total = sum(j["duration"] for j in jobs)
    print(f"{M['name']}: {len(jobs)} runs, {total / 60:.1f} min of {'robot' if a.backend == 'real' else 'simulated'} time")
    if a.dry:
        for j in jobs:
            print(f"  {j['controller']:18s} {j['label']:12s} {j['condition']:15s} rep{j['rep']} {j['duration']:.0f}s {j['refs']}")
        return
    rows = []
    t0 = time.time()
    if a.backend == "sim":
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(_sim_worker, [(j, env, figs, a.gains) for j in jobs])):
                rows.append(r)
                print(f"  [{i + 1}/{len(jobs)}] {r['controller']:18s} {r['signal']:12s} {r['condition']:14s} "
                      f"gap {r.get('gap_rms', float('nan')):.3f} deg  {r.get('aborted') or ''}", flush=True)
    else:
        last_cond = None
        for i, j in enumerate(jobs):
            if j["condition"] != last_cond and j.get("prompt"):
                input(f"\n=== 조건 '{j['condition']}': {j['prompt']}. 준비되면 Enter ")
            last_cond = j["condition"]
            print(f"\n[{i + 1}/{len(jobs)}] {j['controller']} | {j['label']} | {j['condition']} | rep {j['rep']} | {j['duration']:.0f}s")
            if not a.yes:
                s = input("  Enter = 실행, s = 건너뛰기, q = 중단: ").strip().lower()
                if s == "q":
                    break
                if s == "s":
                    continue
            r = run_job(j, "real", side=a.side, envelope_samples=env, fig_dir=figs, gains_tag=a.gains,
                        dds=dict(domain=a.domain, namespace=a.namespace))
            rows.append(r)
            print(f"  gap {r.get('gap_rms', float('nan')):.3f} deg, ss_err {r.get('ss_err', float('nan')):.3f} deg"
                  + (f"  ABORT {r['aborted']}" if r.get("aborted") else ""))
            time.sleep(a.rest)
    p = summarize(rows, out, M["name"])
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {p}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)          # DDS teardown can hang (backends.DDSBackend.close)
