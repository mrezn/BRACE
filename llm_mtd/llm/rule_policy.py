"""Scripted (non-LLM) controller with the same interface as the LLM.

It reads the same state summary zeta_k and applies fixed threat -> counter rules.
It serves two purposes: (i) the ``mock`` provider for tests / dry runs without
network access, and (ii) the ``rule_ctrl`` baseline, which isolates the value of
the LLM's semantic reasoning from the value of the controller architecture.
"""

from __future__ import annotations

import math
from typing import Any

from .parser import LLMDecision

COUNTERS = {
    "availability_attack": ["GD6", "GD2", "GD1"],
    "data_destruction": ["GD7", "GD8", "GD5", "GD2"],
    "recon_lateral": ["GD4", "GD2", "GD3"],
    "credential_threat": ["GD7", "GD3"],
    "high_lateral_spread": ["GD4", "GD8"],
    "low_detection": ["GD5"],
}


def _base(sid: str) -> str:
    return sid.split("v")[0]


def rule_decision(summary: dict[str, Any]) -> LLMDecision:
    attacker = summary["attacker"]["population"]
    dominant = max(attacker, key=attacker.get)
    state = summary["state"]
    tags: list[str] = []
    tags.append({"GA1": "availability_attack", "GA2": "data_destruction", "GA3": "recon_lateral"}[dominant])
    if state.get("credential_based"):
        tags.append("credential_threat")
    if float(summary["lateral"].get("xi_expected", 0.0)) > 1.5:
        tags.append("high_lateral_spread")
    if float(summary["context"].get("detection_rate_recent", 1.0)) < 0.3:
        tags.append("low_detection")
    active = summary["active"]
    mean_dc = sum(a["DC"] * a["q"] for a in active)
    if mean_dc > 5.0:
        tags.append("cost_pressure")
    tags = tags[:4] or ["stable"]

    wanted: list[str] = []
    for tag in tags:
        for sid in COUNTERS.get(tag, []):
            if sid not in wanted:
                wanted.append(sid)
    ids = [a["id"] for a in active]
    fit = {a["id"]: float(a.get("fitness", 0.5)) for a in active}
    scores = {}
    for sid in ids:
        bonus = 0.0
        if _base(sid) in wanted:
            bonus = 1.0 - 0.15 * wanted.index(_base(sid))
        scores[sid] = math.exp(2.0 * fit[sid] + bonus)
    total = sum(scores.values())
    sigma = {sid: scores[sid] / total for sid in ids}

    mutation: dict[tuple[str, str], float] = {}
    counters_active = [sid for sid in ids if _base(sid) in wanted]
    if counters_active:
        best = counters_active[0]
        worst = min(ids, key=lambda s: fit[s])
        if worst != best:
            mutation[(worst, best)] = 0.08

    promote = demote = None
    if summary.get("trigger"):
        pool_ids = [p["id"] for p in summary.get("pool", [])]
        for sid in wanted:
            if sid in pool_ids:
                promote = sid
                break
        candidates = summary["budget"].get("demotion_candidates", [])
        if candidates:
            demote = candidates[0]
        elif promote and len(ids) >= int(summary["budget"]["max_active"]):
            q = {a["id"]: a["q"] for a in active}
            non_counter = [s for s in ids if _base(s) not in wanted] or ids
            demote = min(non_counter, key=lambda s: q[s])
    return LLMDecision(sigma=sigma, mutation=mutation, promote=promote, demote=demote, tags=tags,
                       rationale=f"rule: dominant={dominant}, tags={tags}", ok=True, source="rule")
