"""Experiment matrices (experiments/*.yaml) -> jobs -> runs -> metrics table.

Matrix file:
  name: core
  duration: 12
  envelope_samples: 100
  blocks:
    - controllers: [fw_torque_match, pd, lqr]
      refs: [{label: step_p, pitch: "step:amp_deg=5,period=4,cycles=2", roll: hold}]
      conditions: [nominal, load]
      reps: 3
      excitation: null | "sweep:..."   exc_axis: pitch
      disturbance: null | "dist:amp=3,t0=6,T=1"   dist_axis: pitch
      friction_ff: 0
Conditions: nominal | load (1 kg at the toe) | jacobian_error (constant J_a at zero) | end_pose (+15 deg pitch offset)
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import AXES, RESULTS, load_yaml
from . import signals as S

CONDITIONS = {
    "nominal": dict(),
    "load": dict(plant="load", prompt="발끝(발목 축 앞 0.15 m)에 1 kg 추를 단다"),
    "jacobian_error": dict(jacobian="zero"),
    "end_pose": dict(offset_deg=15.0, prompt="(자동) 피치 +15° 자세에서 시험"),
}


def _with_offset(spec, off):
    if not off or spec.startswith("replay"):
        return spec
    kind, kw = S.parse(spec)
    kw["offset_deg"] = kw.get("offset_deg", 0.0) + off
    return kind + ":" + ",".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items())


def expand(matrix):
    M = load_yaml(matrix) if isinstance(matrix, str) else matrix
    jobs = []
    for b in M["blocks"]:
        for cond in b.get("conditions", ["nominal"]):
            C = CONDITIONS[cond]
            for ref_ in b["refs"]:
                for ctrl in b["controllers"]:
                    for rep in range(int(b.get("reps", 1))):
                        refs = (_with_offset(ref_["pitch"], C.get("offset_deg", 0.0)), ref_.get("roll", "hold"))
                        jobs.append(dict(controller=ctrl, refs=refs, label=ref_["label"], condition=cond, rep=rep,
                                         duration=float(ref_.get("duration", b.get("duration", M.get("duration", 12.0)))),
                                         excitation=b.get("excitation"), exc_axis=AXES.index(b.get("exc_axis", "pitch")),
                                         disturbance=b.get("disturbance"), dist_axis=AXES.index(b.get("dist_axis", "pitch")),
                                         jacobian=C.get("jacobian", "exact"), plant=C.get("plant", "nominal"),
                                         friction_ff=float(b.get("friction_ff", 0.0)), prompt=C.get("prompt")))
    return M, jobs


def job_tag(j):
    return f"{j['label']}_{j['condition']}_r{j['rep']}"


def evaluate(L, job, envelope_samples=0):
    from .metrics import axis_metrics, estimation_metrics
    row = dict(controller=job["controller"], signal=job["label"], condition=job["condition"], rep=job["rep"],
               log=L.get("path"), aborted=json.loads(str(L["meta"])).get("aborted"))
    moving = [i for i in (0, 1) if job["refs"][i] != "hold"]
    if len(moving) == 2:
        axes = [0, 1]
    elif moving:
        axes = moving
    else:                                   # both held: the axis that is excited / disturbed
        axes = [job["dist_axis"] if job.get("disturbance") else job.get("exc_axis", 0)]
    for a in axes:
        mt = axis_metrics(L, a, envelope=envelope_samples or False)
        mt.update(estimation_metrics(L, a))
        for k, v in mt.items():
            row[f"{AXES[a]}_{k}" if len(axes) > 1 else k] = v
    if len(axes) > 1:                       # both moving: also the plain key = mean of the two axes (summary tables)
        for k in mt:
            vals = [row.get(f"{AXES[a]}_{k}") for a in axes]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                row[k] = float(np.mean(vals))
    row["axis"] = "both" if len(axes) > 1 else AXES[axes[0]]
    return row


# One DDSBackend per process, reused by every real run. A second LowStateSubscriber on the same topic in the same
# process blocks forever in sub.init() (the first one is never freed: its callback refers back to the backend), so
# run_matrix --backend real hung at the start of run 2 (reproduced 12-18 on the loopback bridge). Reuse is equivalent
# to a fresh backend: run() -> start() -> begin_hold() re-captures the hold pose and restarts the gain ramp each run.
_DDS = {}


def run_job(job, backend_kind="sim", side="left", seed=None, envelope_samples=0, fig_dir=None, log_dir=None, gains_tag="active", dds=None):
    from .backends import DDSBackend, SimBackend
    from .runner import load_gains, run
    G = None if job["controller"] in ("fw_torque_match", "sysid") else load_gains(gains_tag)
    if backend_kind == "sim":
        be = SimBackend(condition=job["plant"], seed=(seed if seed is not None else 1000 + job["rep"]), side=side)
    else:
        key = (side, (dds or {}).get("domain"), (dds or {}).get("namespace"))
        if key not in _DDS:
            _DDS[key] = DDSBackend(side=side, **(dds or {}))
        be = _DDS[key]
    try:
        L = run(be, job["controller"], job["refs"], job["duration"], excitation=job["excitation"], exc_axis=job["exc_axis"],
                disturbance=job["disturbance"], dist_axis=job["dist_axis"], jacobian=job["jacobian"], gains=G,
                tag=job_tag(job), log_dir=log_dir, quiet=True, friction_ff=job["friction_ff"],
                meta_extra=dict(job={k: v for k, v in job.items() if k != "prompt"}))
    finally:
        if backend_kind != "sim":
            be.close()
    row = evaluate(L, job, envelope_samples)
    if fig_dir and job["rep"] == 0:
        from .plots import run_figure
        ax = (1 if job["refs"][1] != "hold" else (job["dist_axis"] if job.get("disturbance") else job.get("exc_axis", 0))) \
            if job["refs"][0] == "hold" else 0
        row["figure"] = run_figure(L, os.path.join(fig_dir, f"{job['controller']}_{job_tag(job)}.png"), axis=ax,
                                   title=f"{job['controller']} | {job['label']} | {job['condition']}")
    return row


def summarize(rows, out_dir, name):
    import csv
    os.makedirs(out_dir, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    first = ["controller", "signal", "condition", "rep", "axis", "aborted"]
    keys = first + [k for k in keys if k not in first]
    with open(os.path.join(out_dir, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    metrics = ["gap_rms", "gap_max", "envelope_in", "ss_err", "rise", "overshoot", "err_rms", "tau_rms", "tau_max",
               "osc", "recovery", "dist_peak", "coupling", "foot_err_max", "vel_err_rms", "foot_vs_estimate_rms_deg"]
    metrics = [m for m in metrics if any(m in r for r in rows)]
    groups = {}
    for r in rows:
        groups.setdefault((r["signal"], r["condition"], r["controller"]), []).append(r)
    lines = [f"# {name}: mean ± std over repetitions\n"]
    lines.append("| signal | condition | controller | n | aborted | " + " | ".join(metrics) + " |")
    lines.append("|" + "---|" * (5 + len(metrics)))
    for (sg, cd, ct), rs in sorted(groups.items()):
        cells = []
        for m in metrics:
            v = np.array([r.get(m, np.nan) for r in rs], float)
            v = v[np.isfinite(v)]
            cells.append(f"{v.mean():.3g} ± {v.std():.2g}" if len(v) > 1 else (f"{v.mean():.3g}" if len(v) else "-"))
        ab = sum(1 for r in rs if r.get("aborted"))
        lines.append(f"| {sg} | {cd} | {ct} | {len(rs)} | {ab} | " + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    from .plots import bar_summary
    for m in ("gap_rms", "ss_err", "tau_rms", "recovery", "osc", "envelope_in"):
        if any(m in r for r in rows):
            bar_summary(rows, m, os.path.join(out_dir, f"bar_{m}.png"))
    return os.path.join(out_dir, "summary.md")


def results_dir(name, backend_kind):
    return os.path.join(RESULTS, name, backend_kind)
