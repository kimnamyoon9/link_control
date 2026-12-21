"""Plant backends with one interface, so the same runner drives the virtual plant and the robot.

  read()  -> dict(theta, thetadot, tau_est, temp, t, age)     motor side of the ankle under test (2 motors)
  send(cmd)  cmd = dict(q, dq, kp, kd, tau) per motor           LowCmd motor-command semantics
  realtime   True: the runner keeps the period with the wall clock

DDSBackend: rt/lowstate -> rt/lowcmd through igris_c_sdk (gmt env). All 31 motors are sent in MS mode;
every motor except the two under test holds its start pose with the hold gains of config/robot_limits.json
(gains ramped in over hold.ramp_s), exactly like hangman/real/hang_play.py.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np

from . import CONFIG, load_yaml
from .plant import VirtualPlant


class SimBackend:
    realtime = False

    def __init__(self, condition="nominal", Ts=0.002, seed=0, side="left", overrides=None):
        self.plant = VirtualPlant(condition=condition, Ts=Ts, seed=seed, side=side, overrides=overrides)
        self.side, self.condition = side, condition

    def start(self, q0):
        self.plant.reset(q0)

    def begin_hold(self):
        pass

    def hold_gains(self):
        return np.full(2, 300.0), np.full(2, 2.5)

    def read(self):
        m = self.plant.measure()
        m.update(temp=np.zeros(2), age=0.0, q_fw=None, robot_state="SIM")
        return m

    def send(self, cmd):
        self.plant.step(cmd)

    def truth(self):
        return self.plant.truth()

    def close(self):
        pass


class DDSBackend:
    realtime = True

    def __init__(self, side="left", domain=None, namespace=None, dry_run=False, cyclonedds_xml=None):
        import igris_c_sdk as sdk
        self.sdk, self.side, self.dry = sdk, side, dry_run
        R = load_yaml("robot.yaml")
        self.R = R
        L = json.load(open(os.path.join(CONFIG, "robot_limits.json")))
        self.NM = len(L["motor_names"])
        self.names = L["motor_names"]
        self.kp_hold, self.kd_hold = np.array(L["kp"], float), np.array(L["kd"], float)
        self.slots = list(R["slots"][f"{side}_ankle"])
        d = R["dds"]
        dom = d["domain"] if domain is None else domain
        ns = d["namespace"] if namespace is None else namespace
        xml_path = d.get("cyclonedds_xml") if cyclonedds_xml is None else cyclonedds_xml
        xml = ""                                     # empty: CycloneDDS reads CYCLONEDDS_URI (hangman way)
        if xml_path:
            with open(os.path.expanduser(xml_path)) as f:
                xml = f.read()                       # same as RobotIo::initialize in igris_c_gmt_public_joint
        self.ch = sdk.ChannelFactory.Instance()
        self.ch.Init(dom, ns, xml)
        if not self.ch.IsInitialized():
            raise SystemExit("ChannelFactory init failed")
        self.lock = threading.Lock()
        self.n = 0
        self.t_rx = 0.0
        self.qj = np.zeros(self.NM); self.q = np.zeros(self.NM); self.dq = np.zeros(self.NM); self.tau = np.zeros(self.NM); self.temp = np.zeros(self.NM)
        self.robot_state = None
        self.sub = sdk.LowStateSubscriber("rt/lowstate", sdk.QosProfile.SensorData())
        if not self.sub.init(self._on_state):
            raise SystemExit("LowState subscribe failed")
        # igris_c_gmt_public_joint subscribes with Default QoS; a best-effort volatile reader (SensorData) is
        # compatible with any writer QoS, so it also works against hang_sim_bridge.
        self.rsub = sdk.RobotStateSubscriber("rt/robotstate", sdk.QosProfile.SensorData())
        self.rsub.init(self._on_robot)
        self.pub = None
        if not dry_run:
            self.pub = sdk.LowCmdPublisher("rt/lowcmd", sdk.QosProfile.SensorData())
            if not self.pub.init():
                raise SystemExit("LowCmd publisher init failed")
        self.cmd = sdk.LowCmd()
        self.cmd.kinematic_modes([sdk.KinematicMode.MS] * 5)
        self.seq = 0
        self.q_hold = None
        self.t_start = None

    # ---------------------------------------------------------------- DDS callbacks
    def _on_state(self, msg):
        ms = msg.motor_state()
        q = np.array([m.q() for m in ms]); dq = np.array([m.dq() for m in ms])
        tau = np.array([m.tau_est() for m in ms]); temp = np.array([m.temperature() for m in ms], float)
        js = msg.joint_state()
        qj = np.array([js[i].q() for i in self.slots])   # firmware forward kinematics of the ankle (PJS view)
        with self.lock:
            self.q, self.dq, self.tau, self.temp, self.qj = q, dq, tau, temp, qj
            self.n += 1
            self.t_rx = time.monotonic()

    def _on_robot(self, msg):
        self.robot_state = msg.state()

    def snap(self):
        with self.lock:
            return self.q.copy(), self.dq.copy(), self.tau.copy(), self.temp.copy(), self.n, time.monotonic() - self.t_rx

    def joint_state(self):
        with self.lock:
            return self.qj.copy()

    # ---------------------------------------------------------------- interface
    def wait_state(self, timeout=5.0):
        t0 = time.monotonic()
        while self.snap()[4] == 0:
            if time.monotonic() - t0 > timeout:
                raise SystemExit("no LowState for 5 s (domain / namespace / network)")
            time.sleep(0.01)

    def start(self, q0=None):
        self.wait_state()
        self.begin_hold()
        LOW = (self.sdk.RobotControlState.ROBOT_STATE_LOW, self.sdk.RobotControlState.ROBOT_STATE_WALK_LOW)
        t0 = time.monotonic()
        while self.robot_state is None and time.monotonic() - t0 < 1.0:
            time.sleep(0.01)
        if self.robot_state not in LOW:
            print(f"[warning] robot state {self.robot_state} is not LOW; commands may be ignored")

    def begin_hold(self):
        """Capture every motor's current angle as its hold target and restart the gain ramp."""
        q, *_ = self.snap()
        self.q_hold = q.copy()
        self.t_start = time.monotonic()

    def robot_state_name(self):
        s = self.robot_state
        return "?" if s is None else str(getattr(s, "name", s)).replace("RobotControlState.", "")

    def read(self):
        q, dq, tau, temp, n, age = self.snap()
        s = self.slots
        t0 = self.t_start if self.t_start is not None else 0.0
        return dict(theta=q[s], thetadot=dq[s], tau_est=tau[s], temp=temp[s], t=time.monotonic() - t0,
                    age=age, all_q=q, q_fw=self.joint_state(), robot_state=self.robot_state_name())

    def send(self, c):
        ramp = min(1.0, (time.monotonic() - self.t_start) / self.R["hold"]["ramp_s"])
        g = 0.3 + 0.7 * ramp
        ms = self.cmd.motors()
        for i in range(self.NM):
            m = ms[i]
            m.id(i)
            m.q(float(self.q_hold[i])); m.dq(0.0); m.tau(0.0)
            m.kp(float(self.kp_hold[i] * g)); m.kd(float(self.kd_hold[i] * np.sqrt(g)))
        for k, i in enumerate(self.slots):
            m = ms[i]
            m.q(float(c["q"][k])); m.dq(float(c["dq"][k])); m.tau(float(c["tau"][k]))
            m.kp(float(c["kp"][k])); m.kd(float(c["kd"][k]))
        h = self.cmd.header()
        self.seq += 1
        now = time.time()
        h.seq(self.seq); h.sec(int(now)); h.nanosec(int((now % 1) * 1e9))
        if self.pub is not None:
            self.pub.write(self.cmd)

    def hold_gains(self):
        return self.kp_hold[self.slots], self.kd_hold[self.slots]

    def truth(self):
        return None

    def close(self):
        """Nothing to do: stopping the SDK subscribers/publisher can block forever (seen in hang_play on 11-15 and
        in the bridge rehearsal). Scripts end the process with os._exit after saving results."""
        self.closed = True
