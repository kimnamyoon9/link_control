"""IGRIS-C 4-bar ankle controller (MEC799 final project).

Layers (docs/plan.md section 0):
  lower : kinematics.py  - linkage FK / Jacobian, motor <-> joint space
  upper : controllers.py - per-axis engine (estimator + state feedback + reference model + integral + DOB)
Tools:   reference.py (Isaac Lab actuator replica), plant.py (virtual plant), sysid.py, design.py,
         backends.py (sim / DDS), runner.py (500 Hz loop), metrics.py, plots.py
"""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "config")
LOGS = os.path.join(ROOT, "logs")
RESULTS = os.path.join(ROOT, "results")
AXES = ("pitch", "roll")


def load_yaml(name):
    path = name if os.path.isabs(name) else os.path.join(CONFIG, name)
    with open(path) as f:
        return yaml.safe_load(f)


def save_yaml(name, data):
    path = name if os.path.isabs(name) else os.path.join(CONFIG, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return path


def load_model(prefer_identified=True):
    """Design model: bench-identified (model_identified.yaml) > real-robot estimates (model_measured.yaml) > prior."""
    ident = os.path.join(CONFIG, "model_identified.yaml")
    if prefer_identified and os.path.exists(ident):
        return load_yaml(ident)
    if prefer_identified and os.path.exists(os.path.join(CONFIG, "model_measured.yaml")):
        return load_yaml("model_measured.yaml")
    return load_yaml("model_prior.yaml")
