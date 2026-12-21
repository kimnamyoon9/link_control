"""Live control engine behind scripts/gui.py: one 500 Hz process that owns the robot connection.

The GUI process only draws; this process keeps the period, so a slow redraw can never stall the robot.
  GUI -> engine : multiprocessing Queue of command dicts (see Engine.handle)
  engine -> GUI : shared-memory ring buffer of telemetry rows (CHANNELS) + a Queue of status / message dicts

Modes (same safety idea as igris_c_gmt_public_joint: nothing is published until asked, then every slot is sent):
  MONITOR  connected, reading LowState only, nothing published (geometry / firmware FK check)
  HOLD     every motor holds its pose with the hold PD of robot_limits.json (gains ramped in, MS mode);
           the ankle can be moved smoothly to a joint target ("move to")
  ACTIVE   the ankle runs the selected controller on q_des (manual target + optional signal), other motors hold.
           controller "fw_torque_match" = the deployment's ParallelJointController torque_match (C0),
           every other name = an engine of config/gains/<tag>.yaml, output through tau_m = J_a(q)^-T tau_j
Any safety trip in ACTIVE, or a silent GUI (heartbeat), drops to HOLD at the current motor angles.

Recording: rows are kept at the full 500 Hz and saved as logs/<date>/<time>_<sim|real>_gui_<controller>_<tag>.npz
with the same keys as runner.run (metrics.py / plots.py work on them) plus q_isaac, q_fw, cons_err, mode, ctrl.
"""
from __future__ import annotations

import json
import os
import queue
import time
import traceback
from datetime import datetime

import numpy as np

from . import AXES, LOGS, load_yaml
from . import signals as S

MODES = ("OFF", "MONITOR", "HOLD", "ACTIVE")
OFF, MONITOR, HOLD, ACTIVE = range(4)
Ts = 0.002

# telemetry / recording row layout: name -> width
CHANNELS = dict(t=1, mode=1, ctrl=1, r=2, q=2, qd=2, q_isaac=2, q_fw=2, cons_err=1, theta=2, thetadot=2,
                tau_j=2, tau_m=2, tau_est=2, d_hat=2, xi=2, x_ref=4, x_hat=6, exc=2, dist=2, q_foot=2, q_motor=2,
                loop_dt=1, age=1, temp=2, t_backend=1)
OFFS = {}
_o = 0
for _k, _w in CHANNELS.items():
    OFFS[_k] = slice(_o, _o + _w)
    _o += _w
NCH = _o


def ring_size(seconds):
    return int(seconds / Ts)


def controller_names(gains_tag="active"):
    from .runner import load_gains
    try:
        G = load_gains(gains_tag)
        names = list(G["controllers"])
    except Exception:
        names = []
    return ["fw_torque_match"] + [n for n in names if n != "sysid"]


class Recorder:
    def __init__(self):
        self.rows, self.on, self.t0, self.meta = [], False, None, {}

    def start(self, meta):
        self.rows, self.on, self.t0, self.meta = [], True, time.monotonic(), meta

    def add(self, row):
        if self.on:
            self.rows.append(row.copy())

    def seconds(self):
        return len(self.rows) * Ts

    def stop(self, extra_meta=None, done=None):
        """Save in a background thread (compressing a long log must not stall the 500 Hz loop);
        done(path, metrics) is called when the file is written."""
        self.on = False
        rows, self.rows = self.rows, []
        if not rows:
            return
        import threading
        threading.Thread(target=lambda: done(*self._save(rows, extra_meta)), daemon=False).start()

    def _save(self, rows, extra_meta):
        X = np.array(rows)
        del rows
        L = {k: X[:, OFFS[k]] for k in CHANNELS}
        t_rec = L["t"][:, 0] - L["t"][0, 0]
        L["t"] = np.stack([t_rec, L.pop("t_backend")[:, 0]], 1)          # runner layout: [t, backend t]
        meta = dict(self.meta)
        meta.update(extra_meta or {})
        meta["duration"] = float(t_rec[-1]) if len(t_rec) else 0.0
        meta["end"] = datetime.now().isoformat(timespec="seconds")
        L["meta"] = json.dumps(meta)
        d = os.path.join(LOGS, datetime.now().strftime("%Y%m%d"))
        os.makedirs(d, exist_ok=True)
        tag = meta.get("tag") or "run"
        name = f"{datetime.now().strftime('%H%M%S')}_{meta.get('backend_kind', 'x')}_gui_{meta.get('controller_now', 'none')}_{tag}.npz"
        path = os.path.join(d, name)
        np.savez_compressed(path, **L)
        return path, quick_metrics(L)


def quick_metrics(L):
    """Numbers shown in the GUI after a recording: tracking of the live Isaac nominal model while ACTIVE."""
    act = L["mode"][:, 0] == ACTIVE
    out = dict(active_s=float(act.sum() * Ts))
    if act.sum() < 10:
        return out
    act &= np.isfinite(L["q_isaac"]).all(1) & np.isfinite(L["r"]).all(1)
    for i, ax in enumerate(AXES):
        q, qi, r = L["q"][act, i], L["q_isaac"][act, i], L["r"][act, i]
        out[ax] = dict(gap_rms_deg=float(np.degrees(np.sqrt(np.mean((q - qi) ** 2)))),
                       err_rms_deg=float(np.degrees(np.sqrt(np.mean((q - r) ** 2)))),
                       tau_rms=float(np.sqrt(np.mean(L["tau_j"][act, i] ** 2))))
    return out


class Engine:
    def __init__(self, cmd_q, msg_q, ring, widx):
        self.cmd_q, self.msg_q, self.ring, self.widx = cmd_q, msg_q, ring, widx
        self.R = load_yaml("robot.yaml")
        self.Rf = load_yaml("reference.yaml")
        self.sf, self.gc = self.R["safety"], self.R["gui"]
        self.nring = len(ring) // NCH
        self.backend = None
        self.kin = None
        self.mode = OFF
        self.rec = Recorder()
        self.row = np.full(NCH, np.nan)
        self.last_hb = time.monotonic()
        self.torque_fraction = float(self.sf["torque_fraction"])
        self.ctrl_names = controller_names()
        self.ctrl_name, self.ctrl, self.tm, self.cmd_tm = None, None, None, None
        self.jacobian = "exact"
        self.gains_tag = "active"
        self.manual = np.zeros(2)            # manual joint target [rad]
        self.r_held = np.zeros(2)
        self.sig = None                      # dict(r, exc, dist, k, n)
        self.k = 0
        self.err_time = 0.0
        self.hold_traj = None
        self.th_hold = None
        self.last_status = 0.0
        self.abort_reason = None
        self.backend_kind = None
        self.r_hold = None
        self.dry = False
        self.late = 0                        # LowState samples older than stale_state_s while ACTIVE

    # ------------------------------------------------------------------ messaging
    def say(self, text, level="info"):
        self.msg_q.put(dict(type="log", text=text, level=level, t=time.time()))

    def status(self, m=None, force=False):
        now = time.monotonic()
        if not force and now - self.last_status < 0.1:
            return
        self.last_status = now
        st = dict(type="status", mode=MODES[self.mode], controller=self.ctrl_name, recording=self.rec.on,
                  rec_s=self.rec.seconds(), torque_fraction=self.torque_fraction, jacobian=self.jacobian,
                  gains_tag=self.gains_tag, controllers=self.ctrl_names, backend=self.backend_kind,
                  side=getattr(self.backend, "side", None), manual_deg=np.degrees(self.manual).tolist(),
                  signal=None if self.sig is None else dict(t=self.sig["k"] * Ts, T=self.sig["n"] * Ts,
                                                             spec=self.sig["spec"]),
                  abort=self.abort_reason, late=self.late)
        if m is not None:
            st.update(robot_state=m.get("robot_state"), age_ms=float(m["age"]) * 1e3,
                      temp=np.asarray(m["temp"], float).tolist(), theta=np.asarray(m["theta"], float).tolist())
        self.msg_q.put(st)

    # ------------------------------------------------------------------ commands
    def handle(self, c):
        op = c["op"]
        if op == "heartbeat":
            return
        if op == "connect":
            return self.connect(c)
        if op == "quit":
            raise SystemExit
        if op == "torque_fraction":
            self.torque_fraction = float(np.clip(c["value"], 0.05, 1.0))
            if self.backend is not None:
                self.say(f"torque fraction {self.torque_fraction:.2f} (motor cap "
                         f"{self.torque_fraction * self.sf['motor_torque_limit']:.0f} Nm)")
            return
        if op == "gains_tag":
            self.gains_tag = c["value"]
            self.ctrl_names = controller_names(self.gains_tag)
            if self.backend is not None:
                self.say(f"gains {self.gains_tag}: {len(self.ctrl_names)} controllers")
            return
        if self.backend is None:
            self.say(f"'{op}': not connected", "warn")
            return
        if op == "monitor":
            if self.mode == ACTIVE:
                self.say("stop the controller first", "warn")
                return
            self.mode = MONITOR
            self.say("MONITOR: publishing stopped (the drives keep the last command they received)", "warn")
        elif op == "hold":
            self.enter_hold("operator")
        elif op == "move_to":
            if self.mode != HOLD:
                self.say("move_to needs HOLD", "warn")
                return
            self.move_to(np.radians([c["pitch_deg"], c["roll_deg"]]))
        elif op == "activate":
            self.activate(c.get("controller"), c.get("jacobian", "exact"))
        elif op == "set_target":
            self.manual = self.clamp(np.radians([c["pitch_deg"], c["roll_deg"]]))
        elif op == "signal_start":
            self.signal_start(c)
        elif op == "signal_stop":
            self.signal_stop("operator")
        elif op == "record":
            self.record(c)
        else:
            self.say(f"unknown command {op}", "warn")

    def connect(self, c):
        if self.backend is not None:
            self.say("already connected (disconnect restarts the engine)", "warn")
            return
        from .kinematics import AnkleLinkage
        side = c.get("side", "left")
        kind = c["backend"]
        try:
            if kind == "sim":
                from .backends import SimBackend
                self.backend = SimBackend(condition=c.get("condition", "nominal"), Ts=Ts, side=side)
                self.backend.start(np.zeros(2))
            else:
                from .backends import DDSBackend
                self.backend = DDSBackend(side=side, domain=c.get("domain"), namespace=c.get("namespace") or None,
                                          dry_run=bool(c.get("dry_run")), cyclonedds_xml=c.get("xml") or None)
                self.backend.wait_state(5.0)
                t0 = time.monotonic()
                while self.backend.robot_state is None and time.monotonic() - t0 < 1.0:
                    time.sleep(0.01)
        except BaseException as e:                       # SystemExit from the backend too
            self.backend = None
            self.say(f"connect failed: {e}", "error")
            return
        self.backend_kind = "sim" if kind == "sim" else "real"
        self.dry = bool(c.get("dry_run"))
        self.kin = AnkleLinkage(side)
        side_key = f"{side}_ankle"
        self.jmin = np.array(self.R["joint_limits"][side_key]["min"]) + self.gc["joint_limit_margin"]
        self.jmax = np.array(self.R["joint_limits"][side_key]["max"]) - self.gc["joint_limit_margin"]
        self.mlo = np.array(self.R["motor_position_min"][side_key]) + self.sf["motor_limit_margin"]
        self.mhi = np.array(self.R["motor_position_max"][side_key]) - self.sf["motor_limit_margin"]
        self.mode = MONITOR
        m = self.backend.read()
        q, _, _ = self.kin.state(m["theta"], m["thetadot"])
        self.manual = self.clamp(q)
        self.say(f"connected: {kind} {side} ankle, q = {np.degrees(q).round(2)} deg, robot state {m.get('robot_state')}"
                 + ("  [dry-run: nothing will be published]" if self.dry else ""))

    def clamp(self, q):
        return np.clip(np.asarray(q, float), self.jmin, self.jmax)

    def enter_hold(self, why):
        if self.backend is None:
            return
        if self.dry:
            self.say("dry-run connection: MONITOR only (reconnect without dry-run to publish)", "warn")
            return
        m = self.backend.read()
        if self.mode in (OFF, MONITOR):
            self.backend.begin_hold()                    # capture every motor + restart the gain ramp
        self.th_hold = m["theta"].copy()
        self.hold_traj = None
        self.r_hold = None
        if self.mode == ACTIVE:
            self.signal_stop(None)
        self.mode = HOLD
        self.say(f"HOLD ({why})", "warn" if why not in ("operator",) else "info")

    def move_to(self, q_goal):
        q_goal = self.clamp(q_goal)
        m = self.backend.read()
        q, _, _ = self.kin.state(m["theta"], m["thetadot"])
        th1 = self.kin.motor_from_joint(q_goal, m["theta"])
        T = max(1.5, float(np.abs(q_goal - q).max()) / self.gc["move_speed"])
        self.hold_traj = dict(th0=self.th_hold.copy(), th1=th1, t0=time.monotonic(), T=T)
        self.manual = q_goal
        self.say(f"move to {np.degrees(q_goal).round(1)} deg over {T:.1f}s")

    def activate(self, name, jacobian):
        if self.mode != HOLD:
            self.say("activate needs HOLD (other motors must be held first)", "warn")
            return
        if self.hold_traj is not None:
            self.say("wait for the move to finish", "warn")
            return
        from .controllers import AnkleController
        from .runner import TorqueMatch, load_gains
        m = self.backend.read()
        q, _, _ = self.kin.state(m["theta"], m["thetadot"])
        try:
            if name == "fw_torque_match":
                self.tm, self.ctrl = TorqueMatch(self.kin, self.Rf["kp"], self.Rf["kd"], self.R), None
            else:
                G = load_gains(self.gains_tag)
                if name not in G["controllers"]:
                    self.say(f"unknown controller {name}", "error")
                    return
                self.ctrl, self.tm = AnkleController(G["controllers"][name], name), None
                self.ctrl.reset(q)
        except Exception as e:
            self.say(f"controller load failed: {e}", "error")
            return
        from .reference import IsaacAnkleOnline
        self.isaac = [IsaacAnkleOnline(i) for i in range(2)]
        self.manual = self.clamp(q)                       # bumpless: start at the current pose
        self.r_held = self.manual.copy()
        for i in range(2):
            self.isaac[i].reset(q[i], self.r_held[i])
        self.ctrl_name, self.jacobian = name, jacobian
        self.cmd_tm = None
        self.k = 0
        self.err_time = 0.0
        self.abort_reason = None
        self.late = 0
        self.mode = ACTIVE
        if name not in self.ctrl_names:
            self.ctrl_names.append(name)
        self.say(f"ACTIVE: {name} (jacobian {jacobian}, torque fraction {self.torque_fraction:.2f})")

    def signal_start(self, c):
        if self.mode != ACTIVE:
            self.say("signals run only while ACTIVE", "warn")
            return
        specs = [c.get("pitch") or "", c.get("roll") or ""]
        T = max([S.duration(s) for s in specs if s] + [1.0])
        if c.get("torque"):
            kind, kw = S.parse(c["torque"])
            Td = kw.get("t0", 10.0) + kw.get("T", 1.0) + 3.0 if kind == "dist" else S.duration(c["torque"])
            T = max(T, Td)
        T = float(c.get("T") or T)
        n = int(round(T / Ts))
        t = np.arange(n) * Ts
        try:
            r = np.zeros((n, 2))
            for i, s in enumerate(specs):
                if s:
                    r[:, i] = S.reference(s, t)
            exc = np.zeros((n, 2)), np.zeros((n, 2))
            if c.get("torque"):
                ax = AXES.index(c.get("torque_axis", "pitch"))
                kind, _ = S.parse(c["torque"])
                if kind == "dist":
                    exc[1][:, ax] = S.disturbance(c["torque"], t)
                else:
                    exc[0][:, ax] = S.excitation(c["torque"], t)
        except Exception as e:
            self.say(f"signal error: {e}", "error")
            return
        base = self.manual.copy()
        full = self.clamp(base + r)
        if np.abs(full - (base + r)).max() > 1e-9:
            self.say("signal clipped at the joint limits", "warn")
        self.sig = dict(r=full - base, base=base, exc=exc[0], dist=exc[1], k=0, n=n, spec=specs + [c.get("torque") or ""])
        if c.get("auto_record") and not self.rec.on:
            self.record(dict(on=True, tag=c.get("tag") or "signal", note=" | ".join(x for x in self.sig["spec"] if x)))
            self.sig["auto_rec"] = True
        self.say(f"signal {T:.1f}s: pitch '{specs[0]}' roll '{specs[1]}' torque '{c.get('torque') or ''}'")

    def signal_stop(self, why):
        if self.sig is None:
            return
        auto = self.sig.get("auto_rec")
        self.manual = self.clamp(self.sig["base"] + self.sig["r"][min(self.sig["k"], self.sig["n"] - 1)]) \
            if why == "finished" else self.sig["base"]
        self.sig = None
        if why:
            self.say(f"signal stopped ({why})")
        if auto and self.rec.on:
            self.record(dict(on=False))

    def record(self, c):
        if c.get("on"):
            if self.rec.on:
                return
            meta = dict(tag=c.get("tag") or "run", note=c.get("note") or "", backend_kind=self.backend_kind,
                        side=self.backend.side, controller_names=self.ctrl_names, start=datetime.now().isoformat(timespec="seconds"),
                        gains_tag=self.gains_tag, Ts=Ts, torque_fraction=self.torque_fraction,
                        channels={k: v for k, v in CHANNELS.items()}, source="gui")
            self.rec.start(meta)
            self.say(f"recording '{meta['tag']}'")
        elif self.rec.on:
            meta_tag = self.rec.meta.get("tag")
            def done(path, qm):
                self.msg_q.put(dict(type="saved", path=path, metrics=qm, tag=meta_tag))
            self.rec.stop(dict(controller_now=self.ctrl_name or "none", controller_names=list(self.ctrl_names),
                               aborted=self.abort_reason), done)
            self.say(f"recording '{meta_tag}' stopped, saving...")

    # ------------------------------------------------------------------ one control tick
    def tick(self, now, loop_dt):
        b, kin = self.backend, self.kin
        m = b.read()
        q, qd, J = kin.state(m["theta"], m["thetadot"])
        row = self.row
        row[:] = np.nan
        cons = np.nan
        q_fw = m.get("q_fw")
        if q_fw is not None:
            try:
                cons = float(np.abs(kin.motor_from_joint(q_fw, m["theta"]) - m["theta"]).max())
            except Exception:
                cons = np.inf
        why = None
        tau_j = tau_m = np.full(2, np.nan)
        exc = dist = np.zeros(2)
        r = np.full(2, np.nan)
        if self.mode == HOLD:
            kp, kd = b.hold_gains()
            if self.hold_traj is not None:
                h = self.hold_traj
                x = np.clip((now - h["t0"]) / h["T"], 0, 1)
                x = x * x * (3 - 2 * x)
                self.th_hold = h["th0"] + (h["th1"] - h["th0"]) * x
                if x >= 1.0:
                    self.hold_traj = None
                    self.r_hold = None
                    self.say("move done")
            b.send(dict(q=self.th_hold.copy(), dq=np.zeros(2), kp=kp, kd=kd, tau=np.zeros(2)))
            tau_m = kp * (self.th_hold - m["theta"]) - kd * m["thetadot"]
            tau_j = J.T @ tau_m
            if self.hold_traj is None:
                if self.r_hold is None:
                    rh = kin.joint_from_motor(self.th_hold, q)
                    self.r_hold = rh if rh is not None else np.full(2, np.nan)
                r = self.r_hold
        elif self.mode == ACTIVE:
            # reference: manual target (+ signal), held at the policy rate like the deployed policy
            if self.sig is not None:
                s = self.sig
                kk = min(s["k"], s["n"] - 1)
                target = s["base"] + s["r"][kk]
                exc, dist = s["exc"][kk], s["dist"][kk]
                s["k"] += 1
                if s["k"] >= s["n"]:
                    self.signal_stop("finished")
            else:
                target = self.manual
            if self.k % 10 == 0:
                self.r_held = self.clamp(target)
            r = self.r_held
            # safety (runner.run + ParallelJointController consistency check)
            big = np.degrees(np.abs(q - r).max()) > self.sf["max_tracking_error_deg"]
            self.err_time = self.err_time + Ts if big else 0.0
            if self.err_time > self.sf.get("tracking_error_time_s", 0.3):
                why = f"tracking error {np.degrees(np.abs(q - r).max()):.1f} deg for {self.err_time:.2f}s"
            if (m["theta"] < self.mlo).any() or (m["theta"] > self.mhi).any():
                why = why or "motor near position limit"
            if m["age"] > self.sf["stale_state_s"]:
                self.late += 1
                if m["age"] > self.sf.get("stale_abort_s", self.sf["stale_state_s"]):
                    why = why or f"stale state {m['age'] * 1e3:.0f} ms"
            tv = np.asarray(m["temp"])[np.asarray(m["temp"]) < self.sf["invalid_temp_c"]]
            if tv.size and tv.max() > self.sf["max_temp_c"]:
                why = why or f"temperature {tv.max():.0f} C"
            if q_fw is not None and (not np.isfinite(cons) or cons > self.gc["consistency_tolerance_rad"]):
                why = why or f"firmware joint state disagrees with the linkage model ({cons:.3f} rad)"
            if now - self.last_hb > self.gc["heartbeat_timeout_s"]:
                why = why or "GUI heartbeat lost"
            if why is None:
                tau_cap = self.torque_fraction * self.sf["motor_torque_limit"]
                if self.tm is not None:
                    if self.cmd_tm is None or self.k % int(round(self.R["torque_match"]["update_period"] / Ts)) == 0:
                        self.cmd_tm, _ = self.tm.command(r, q, m["theta"], m["thetadot"], J)
                    cmd = self.cmd_tm
                    tau_m = cmd["kp"] * (cmd["q"] - m["theta"]) + cmd["kd"] * (0.0 - m["thetadot"])
                    tau_j = J.T @ tau_m
                else:
                    tau_j = self.ctrl.step(q, qd, r) + exc + dist
                    tau_j = np.clip(tau_j, -self.sf["joint_torque_limit"], self.sf["joint_torque_limit"])
                    Jc = J if self.jacobian == "exact" else kin.jacobian(np.zeros(2))
                    tau_m = np.clip(np.linalg.solve(Jc.T, tau_j), -tau_cap, tau_cap)
                    cmd = dict(q=m["theta"].copy(), dq=np.zeros(2), kp=np.zeros(2),
                               kd=np.full(2, self.sf["safety_kd"]), tau=tau_m)
                b.send(cmd)
                for i in range(2):
                    self.isaac[i].advance(r[i], Ts)
                row[OFFS["q_isaac"]] = [self.isaac[0].q, self.isaac[1].q]
                if self.ctrl is not None:
                    inf = self.ctrl.info()
                    row[OFFS["d_hat"]] = [i["d_hat"] for i in inf]
                    row[OFFS["xi"]] = [i["xi"] for i in inf]
                    row[OFFS["x_ref"]] = np.concatenate([i["x_ref"] for i in inf])
                    xh = np.full(6, np.nan)
                    for a, i in enumerate(inf):
                        xh[3 * a:3 * a + len(i["x_hat"])] = i["x_hat"]
                    row[OFFS["x_hat"]] = xh
            self.k += 1
        elif self.mode == MONITOR:
            pass
        # row
        row[OFFS["t"]] = now
        row[OFFS["t_backend"]] = m["t"]
        row[OFFS["mode"]] = self.mode
        row[OFFS["ctrl"]] = self.ctrl_names.index(self.ctrl_name) if self.ctrl_name in self.ctrl_names else -1
        row[OFFS["r"]], row[OFFS["q"]], row[OFFS["qd"]] = r, q, qd
        row[OFFS["q_fw"]] = q_fw if q_fw is not None else np.nan
        row[OFFS["cons_err"]] = cons
        row[OFFS["theta"]], row[OFFS["thetadot"]] = m["theta"], m["thetadot"]
        row[OFFS["tau_j"]], row[OFFS["tau_m"]], row[OFFS["tau_est"]] = tau_j, tau_m, m["tau_est"]
        row[OFFS["exc"]], row[OFFS["dist"]] = exc, dist
        row[OFFS["loop_dt"]], row[OFFS["age"]], row[OFFS["temp"]] = loop_dt, m["age"], m["temp"]
        tr = b.truth()
        if tr is not None:
            row[OFFS["q_foot"]], row[OFFS["q_motor"]] = tr["q_foot"], tr["q_motor"]
        self.publish_row(row)
        self.rec.add(row)
        if self.rec.on and self.rec.seconds() >= self.gc["record_split_s"]:
            meta = dict(self.rec.meta)
            self.record(dict(on=False))
            self.record(dict(on=True, tag=meta.get("tag"), note=meta.get("note")))
        if why:
            self.abort_reason = why
            self.say(f"ABORT: {why}", "error")
            self.enter_hold("abort")
        self.status(m)

    def publish_row(self, row):
        i = self.widx.value % self.nring
        self.ring[i * NCH:(i + 1) * NCH] = row
        self.widx.value += 1

    # ------------------------------------------------------------------ loop
    def loop(self):
        t_next = time.monotonic()
        t_prev = t_next
        while True:
            t_next += Ts
            while True:
                dtw = t_next - time.monotonic()
                if dtw <= 0:
                    break
                time.sleep(min(dtw, 0.0005) if dtw > 0.0007 else 0)
            now = time.monotonic()
            if now - t_next > 0.05:                         # fell far behind (connect, file save): resync
                t_next = now
            while True:
                try:
                    c = self.cmd_q.get_nowait()
                except queue.Empty:
                    break
                self.last_hb = now
                try:
                    self.handle(c)
                except SystemExit:
                    raise
                except Exception as e:
                    self.say(f"command {c.get('op')} failed: {e}", "error")
                    traceback.print_exc()
            if self.backend is None:
                self.status(None)
                t_prev = now
                continue
            try:
                self.tick(now, now - t_prev)
            except Exception as e:
                traceback.print_exc()
                self.abort_reason = f"exception: {e}"
                self.say(f"ABORT (exception): {e}", "error")
                if self.mode == ACTIVE:
                    self.enter_hold("exception")
            t_prev = now


def engine_main(cmd_q, msg_q, ring, widx):
    """Process entry. Ends with os._exit: stopping the SDK subscribers can block forever (backends.py)."""
    e = Engine(cmd_q, msg_q, ring, widx)
    try:
        e.loop()
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        try:
            if e.rec.on:
                e.record(dict(on=False))
        except Exception:
            traceback.print_exc()
        import threading
        for th in threading.enumerate():
            if th is not threading.current_thread() and not th.daemon:
                th.join(30)
        try:
            msg_q.put(dict(type="exit"))
            time.sleep(0.2)
        except Exception:
            pass
        os._exit(0)
