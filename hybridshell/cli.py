"""Helpers shared by the command-line scripts."""
from __future__ import annotations

import yaml


def apply_overrides(cfg: dict, items) -> dict:
    """Apply ``section.key=value`` overrides (values parsed as YAML)."""
    for item in items or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg
