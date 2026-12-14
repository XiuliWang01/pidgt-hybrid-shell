"""Configuration loading."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def _merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | None = None) -> dict:
    with open(DEFAULT) as fh:
        cfg = yaml.safe_load(fh)
    if path is not None and Path(path).resolve() != DEFAULT:
        with open(path) as fh:
            cfg = _merge(cfg, yaml.safe_load(fh))
    return cfg
