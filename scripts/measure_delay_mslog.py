#!/usr/bin/env python3
"""Command delay from a hangman player log (MS position mode, firmware PD), 12-14.

  python scripts/measure_delay_mslog.py <hang_*_TS_ankle_q_cmd_s1.npz>
Logs: data/hangman_logs/ (copied 12-14; originals in ~/ROBROS_GMT/hangman/real/logs/<date>.tar.zst).
Method 1: measured motor torque tau(t) = g [kp (q_cmd(t-d) - q(t)) + kd (dq_cmd(t-d) - dq(t))] + c, best d.
Method 2: motion only, q_dd(t) regressed on the same PD term with lag d (independent of the torque sensor);
          and q_dd(t) on measured tau(t-d) (torque -> motion lag).
Both give the time from sending q_cmd until the firmware PD acts on it. In MS mode the PD loop itself is local
(no delay in the feedback); in torque mode (LowCmd.tau) the whole feedback would carry the transport part.
"""
import sys

import numpy as np
from scipy.signal import butter, filtfilt

Ts = 0.002
MOTORS = [(7, "Ankle_Out_L"), (8, "Ankle_In_L"), (13, "Ankle_Out_R"), (14, "Ankle_In_R")]


def lagged(x, lag):
    i0 = int(np.floor(lag)); f = lag - i0
    return (1 - f) * np.roll(x, i0) + f * np.roll(x, i0 + 1)


def main(path):
    d = np.load(path)
    m = d["phase"] == "play"
    idx = np.where(m)[0]; idx = idx[(idx > 50) & (idx < len(m) - 50)]
    b, a = butter(2, 25 / 250, "low"); F = lambda x: filtfilt(b, a, x)  # noqa: E731
    print(f"loop dt p50 {np.median(np.diff(d['t_wall'][idx])) * 1e3:.2f} ms, state age p50 {np.median(d['age'][idx]) * 1e3:.2f} ms")
    for j, name in MOTORS:
        qc, q, dq, tau = d["sent_q"][:, j], d["q"][:, j], d["dq"][:, j], d["tau"][:, j]
        kp, kd = d["kp"][:, j], d["kd"][:, j]
        dqc = np.r_[0, np.diff(qc)] / Ts                 # the player sends this velocity feedforward
        qf = F(q); v = np.gradient(qf, Ts); acc = np.gradient(v, Ts)
        r1, r2 = [], []
        for lag in np.arange(0, 12.01, 0.25):
            pd = kp * (lagged(qc, lag) - q) + kd * (lagged(dqc, lag) - dq)
            A = np.c_[pd, np.ones_like(pd)][idx]; c, *_ = np.linalg.lstsq(A, tau[idx], rcond=None)
            r1.append((np.sqrt(np.mean((tau[idx] - A @ c) ** 2)), lag))
            A = np.c_[F(pd), v, np.tanh(v / 0.02), np.ones_like(v), qf][idx]; c, *_ = np.linalg.lstsq(A, acc[idx], rcond=None)
            r2.append((np.sqrt(np.mean((acc[idx] - A @ c) ** 2)), lag))
        r3 = []
        for lag in range(0, 11):
            A = np.c_[F(np.roll(tau, lag)), v, np.tanh(v / 0.02), np.ones_like(v), qf][idx]
            c, *_ = np.linalg.lstsq(A, acc[idx], rcond=None); r3.append((np.sqrt(np.mean((acc[idx] - A @ c) ** 2)), lag))
        print(f"{name}: cmd->torque {min(r1)[1] * 2:.1f} ms | cmd->motion {min(r2)[1] * 2:.1f} ms | measured torque->motion {min(r3)[1] * 2:.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1])
