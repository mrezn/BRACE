"""Robust parsing and validation of the controller output into an LLMDecision."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .prompts import CONTEXT_TAGS


@dataclass
class LLMDecision:
    sigma: dict[str, float] | None = None                    # macro policy over the active set
    mutation: dict[tuple[str, str], float] = field(default_factory=dict)
    promote: str | None = None
    demote: str | None = None
    tags: list[str] = field(default_factory=list)            # L_k (multi-hot over CONTEXT_TAGS)
    theta_mutation: dict[str, Any] | None = None
    rationale: str = ""
    ok: bool = False
    error: str = ""
    source: str = "none"                                     # llm | rule | cache | reuse | fallback
    latency_ms: float = 0.0
    cache_hit: bool = False
    called: bool = False
    model: str = ""

    def embedding(self) -> list[int]:
        return [1 if tag in self.tags else 0 for tag in CONTEXT_TAGS]

    def to_json(self) -> dict[str, Any]:
        return {
            "sigma": self.sigma, "mutation": [[a, b, r] for (a, b), r in self.mutation.items()],
            "promote": self.promote, "demote": self.demote, "tags": self.tags,
            "theta_mutation": self.theta_mutation, "rationale": self.rationale,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "LLMDecision":
        return cls(sigma=data.get("sigma"), mutation={(a, b): float(r) for a, b, r in data.get("mutation", [])},
                   promote=data.get("promote"), demote=data.get("demote"), tags=list(data.get("tags", [])),
                   theta_mutation=data.get("theta_mutation"), rationale=str(data.get("rationale", "")), ok=True)


def extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    depth, start = 0, -1
    for k, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = k
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    value = json.loads(text[start:k + 1])
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    start = -1
    raise ValueError("no JSON object found in the LLM answer")


def _number(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN check


def parse_decision(raw_text: str, active: list[str], pool: list[str], trigger: bool) -> LLMDecision:
    data = extract_json(raw_text)
    decision = LLMDecision(ok=True, source="llm")
    # macro policy: accept the array form and a plain {"GD1": 0.4} mapping
    sigma: dict[str, float] = {}
    macro = data.get("macro_policy")
    if isinstance(macro, dict):
        macro = [{"strategy": k, "weight": v} for k, v in macro.items()]
    for item in macro or []:
        if not isinstance(item, dict):
            continue
        sid, weight = str(item.get("strategy", "")), _number(item.get("weight"))
        if sid in active and weight is not None and weight > 0:
            sigma[sid] = sigma.get(sid, 0.0) + weight
    total = sum(sigma.values())
    decision.sigma = {sid: sigma.get(sid, 0.0) / total for sid in active} if total > 0 else None
    for item in data.get("mutation") or []:
        if not isinstance(item, dict):
            continue
        src, dst, rate = str(item.get("from", "")), str(item.get("to", "")), _number(item.get("rate"))
        if src in active and dst in active and src != dst and rate is not None and rate > 0:
            decision.mutation[(src, dst)] = decision.mutation.get((src, dst), 0.0) + min(rate, 1.0)
    if trigger:
        promote, demote = str(data.get("promote") or "none"), str(data.get("demote") or "none")
        decision.promote = promote if promote in pool else None
        decision.demote = demote if demote in active else None
        tm = data.get("theta_mutation")
        if isinstance(tm, dict) and str(tm.get("base", "none")) != "none" and isinstance(tm.get("changes"), dict):
            changes = {k: v for k, v in ((k, _number(v)) for k, v in tm["changes"].items()) if v is not None}
            if changes:
                decision.theta_mutation = {"base": str(tm["base"]), "changes": changes}
    decision.tags = [t for t in (data.get("context_tags") or []) if t in CONTEXT_TAGS][:4]
    decision.rationale = str(data.get("rationale") or "")[:300]
    if decision.sigma is None:
        decision.error = "macro_policy missing or all-zero"
    return decision
