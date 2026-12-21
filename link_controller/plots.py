"""Figures for the report (course item 7: reference/output, state estimates and control input over time)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import AXES  # noqa: E402
from . import reference as ref  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def run_figure(L, path, axis=0, envelope=False, title=None):
    t = L["t"][:, 0]
    q, r = np.degrees(L["q"][:, axis]), np.degrees(L["r"][:, axis])
    tn, qn, _, _ = ref.nominal(t, L["r"][:, axis], axis, L["q"][0, axis])
    fig, ax = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    if envelope:
        _, lo, hi, _ = ref.envelope(t, L["r"][:, axis], axis, L["q"][0, axis], samples=100)
        te = np.arange(len(lo)) * 0.005
        ax[0].fill_between(te, np.degrees(lo), np.degrees(hi), color="C2", alpha=0.2, label="Isaac training range")
    ax[0].plot(t, r, "k--", lw=0.8, label="r (50 Hz)")
    ax[0].plot(tn, np.degrees(qn), "C2", lw=1.2, label="Isaac nominal")
    ax[0].plot(t, q, "C0", lw=1.0, label="q (encoder FK)")
    if "q_foot" in L and np.isfinite(L["q_foot"][:, axis]).any():
        ax[0].plot(t, np.degrees(L["q_foot"][:, axis]), "C3", lw=0.7, alpha=0.7, label="q foot (sim truth)")
    ax[0].set_ylabel(f"{AXES[axis]} [deg]")
    ax[0].legend(loc="upper right", fontsize=7, ncol=2)
    ax[1].plot(t, q - np.interp(t, tn, np.degrees(qn)), "C0", lw=0.8, label="q - Isaac")
    ax[1].plot(t, q - r, "C1", lw=0.6, alpha=0.7, label="q - r")
    ax[1].set_ylabel("error [deg]")
    ax[1].legend(fontsize=7)
    ax[2].plot(t, L["tau_j"][:, axis], "C0", lw=0.8, label="tau_j")
    if np.isfinite(L["d_hat"][:, axis]).any():
        ax[2].plot(t, L["d_hat"][:, axis], "C3", lw=0.8, label="d_hat (DOB)")
    xh = L["x_hat"][:, 3 * axis:3 * axis + 3]
    if np.isfinite(xh[:, 2]).any():
        ax[2].plot(t, xh[:, 2], "C4", lw=0.8, label="d (KF)")
    ax[2].set_ylabel("torque [Nm]")
    ax[2].legend(fontsize=7)
    ax[3].plot(t, L["qd"][:, axis], "C7", lw=0.5, label="qd (encoder)")
    if np.isfinite(xh[:, 1]).any():
        ax[3].plot(t, xh[:, 1], "C0", lw=0.8, label="qd_hat")
    ax[3].set_ylabel("velocity [rad/s]")
    ax[3].set_xlabel("t [s]")
    ax[3].legend(fontsize=7)
    fig.suptitle(title or os.path.basename(path))
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def bode_figure(ident, path, axis_name):
    f = np.array(ident["frf"]["f"])
    mag, ph, coh = np.array(ident["frf"]["mag"]), np.array(ident["frf"]["phase"]), np.array(ident["frf"]["coh"])
    fig, ax = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    ax[0].loglog(f, mag, "k.", ms=3, label="measured (IV)")
    ax[1].semilogx(f, np.degrees(np.unwrap(ph)), "k.", ms=3)
    s = 2j * np.pi * f
    for i, (name, m) in enumerate(ident["models"].items()):
        p = m["params"]
        G = np.exp(-s * p.get("tau", 0.0)) / (p["J"] * s ** 2 + p["B"] * s + p["k"])
        ax[0].loglog(f, np.abs(G), f"C{i}", lw=1, label=f"{name} (val {m['fit_val']:.0f}%)")
        ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(G))), f"C{i}", lw=1)
    ax[2].semilogx(f, coh, "k", lw=0.8)
    ax[0].set_ylabel("|G| [rad/Nm]")
    ax[1].set_ylabel("phase [deg]")
    ax[2].set_ylabel("coherence")
    ax[2].set_xlabel("f [Hz]")
    ax[0].legend(fontsize=7)
    fig.suptitle(f"identification: {axis_name}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def validation_figure(Y, M, Ts, path, title):
    fig, ax = plt.subplots(1, 1, figsize=(8, 3))
    n = Y.shape[1]
    for i in range(min(8, Y.shape[0])):
        tt = (np.arange(n) + i * (n + 20)) * Ts
        ax.plot(tt, np.degrees(M[i]), "k", lw=0.8)
        ax.plot(tt, np.degrees(Y[i]), "C1", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("q [deg]")
    ax.legend(["measured", "model (k-step)"], fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bar_summary(rows, metric, path, by="controller", group="signal"):
    import collections
    data = collections.defaultdict(dict)
    for r in rows:
        if metric in r and r[metric] == r[metric]:
            data[r[group]].setdefault(r[by], []).append(r[metric])
    groups = sorted(data)
    ctrls = sorted({c for g in data.values() for c in g})
    if not groups or not ctrls:
        return
    fig, ax = plt.subplots(figsize=(max(6, len(ctrls) * 0.6 * len(groups)), 3.5))
    w = 0.8 / len(groups)
    for gi, g in enumerate(groups):
        vals = [np.mean(data[g].get(c, [np.nan])) for c in ctrls]
        err = [np.std(data[g].get(c, [np.nan])) for c in ctrls]
        ax.bar(np.arange(len(ctrls)) + gi * w, vals, w, yerr=err, label=g)
    ax.set_xticks(np.arange(len(ctrls)) + 0.4 - w / 2)
    ax.set_xticklabels(ctrls, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel(metric)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
