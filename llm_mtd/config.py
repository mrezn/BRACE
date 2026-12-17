"""Configuration loading: YAML file + dotted overrides (``controller.lambda=0.5``)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def get_dotted(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def parse_override(text: str) -> tuple[str, Any]:
    """``a.b=0.5`` -> ("a.b", 0.5); the value is parsed as YAML."""
    if "=" not in text:
        raise ValueError(f"override must look like key.path=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(DEFAULT_CONFIG, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if path and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        with open(path, "r", encoding="utf-8") as handle:
            cfg = deep_merge(cfg, yaml.safe_load(handle) or {})
    for item in overrides or []:
        key, value = parse_override(item)
        set_dotted(cfg, key, value)
    return cfg


def resolve_models(cfg: dict[str, Any], names: list[str]) -> list[str]:
    """Expand the ``primary`` / ``compare`` aliases of an experiment."""
    out: list[str] = []
    for name in names:
        if name == "primary":
            out.append(str(cfg["llm"]["primary_model"]))
        elif name == "compare":
            out.extend(str(m) for m in cfg["llm"]["compare_models"])
        else:
            out.append(str(name))
    seen: set[str] = set()
    return [m for m in out if not (m in seen or seen.add(m))]


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Hash of the parts of the config that change simulation results."""
    relevant = {k: cfg.get(k) for k in ("environment", "utility", "game", "controller", "attacker_classes", "scenarios", "seed")}
    llm = dict(cfg.get("llm", {}))
    relevant["llm"] = {k: llm.get(k) for k in ("provider", "effort", "call_every", "history_window", "temperature",
                                            "cache", "cache_q_step", "cache_p_step")}
    relevant["defender_library"] = cfg.get("defender_library") or {}
    blob = json.dumps(relevant, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:10]
