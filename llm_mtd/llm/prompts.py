"""Defender prompt x_k, JSON output contract and the context-tag vocabulary.

The LLM receives the compact state summary zeta_k = (S_k, p(k), q(k), Xi_k, U_k, C_k)
(Eq. 20) and the recent history H_k, and returns Pi_LLM = (L_k, sigma_LLM, M_k)
(Eq. 21) plus the library decision (promote / demote).
"""

from __future__ import annotations

import json
from typing import Any

from ..strategies import ATTACK_STRATEGIES, DEFENSE_LIBRARY, PATH_DESCRIPTIONS

PROMPT_VERSION = "llm_mtd_mutate_v1_2026_11_28"

#: Fixed vocabulary of situation tags; the multi-hot vector over these tags is
#: the semantic context embedding L_k of Eq. (21).
CONTEXT_TAGS = (
    "availability_attack", "data_destruction", "recon_lateral", "credential_threat", "high_lateral_spread",
    "edge_pressure", "cloud_pressure", "cost_pressure", "low_detection", "stable",
)


def _catalog_text() -> str:
    lines = ["Attacker strategies (fixed set G_A):"]
    for a in ATTACK_STRATEGIES.values():
        w = ", ".join(f"{k}={v:.2f}" for k, v in a.weights.items())
        lines.append(f"- {a.id} {a.name}: {a.description} Attribute weights (C/I/A): {w}.")
    lines.append("Attack entry paths:")
    for pid, text in PATH_DESCRIPTIONS.items():
        lines.append(f"- {pid}: {text}")
    lines.append("Defender MTD library G_D (theta = c* concurrent resources, a_r reconfiguration rate, h hop scope, "
                 "layers, kappa timing randomisation, sigma segmentation strictness, delta decoy density, phi rate "
                 "limiting, rho_cred credential rotation, psi failover):")
    for d in DEFENSE_LIBRARY.values():
        lines.append(f"- {d.id} {d.name}: {d.description} theta={json.dumps(d.short(), sort_keys=True)}")
    lines.append(
        "Mechanisms: hopping strategies (high c*, a_r on the attacked layer) raise the defence-success factor beta and "
        "lower the attack success probability theta; kappa lowers the attacker's effective capability; sigma removes "
        "lateral edges (lower xi); delta raises detection and attacker cost; phi blunts volumetric/API-abuse attacks "
        "(GA1) on availability; rho_cred blunts credential-based entry (path P2); psi moves workloads away from the "
        "threatened node (lower resource significance) at a high service-quality cost. Strategies whose layers do not "
        "include the attacked layer have only partial effect.")
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You are the high-level controller of LLM-MTD, a moving target defense for a four-layer
edge-cloud healthcare analytics system (sensor layer, edge layer with sub-servers and VMs, SDN control layer,
cloud layer). You are not a player of the game: an evolutionary (replicator) game between an adaptive attacker
population and the defender population runs underneath you. Each stage you shape the defender's behaviour with:

1. macro_policy: a probability distribution over the ACTIVE defender strategies (sigma_LLM). It is blended with
   the evolutionary mixture q(k) with weight lambda and clipped to a trust region, so give a calibrated
   distribution, not a single choice. Keep a mixed defence unless one strategy is clearly dominant.
2. mutation: a few small transition rates between ACTIVE strategies (row s -> column j means "individuals using s
   switch to j"). Each row's total off-diagonal rate is capped. Use it to move probability from strategies that
   are weak in the current situation toward strategies that counter it. An empty list means no mutation.
3. promote / demote (only on library-trigger stages): promote at most one dormant POOL strategy that counters the
   current threat better than the active ones, and/or demote at most one ACTIVE strategy with low probability,
   low fitness or excessive cost. Respect the active-set budget. Answer "none" when no change is needed.
4. context_tags: up to four tags that summarise the situation (they form the semantic context embedding).

Objective: keep the Security Attribute Loss (SAL) and the lateral spread xi low and the attack success low, while
keeping defence cost (DC = ASSC + NC + AIC) and service impact (NC) within budget. Prefer strategies that counter
the dominant attacker strategy and the current entry path; avoid needless churn.

{_catalog_text()}

Return only one JSON object that follows the required schema. No prose outside the JSON."""


def output_schema(active: list[str], pool: list[str], trigger: bool, theta_mutation: bool = False,
                  rate_max: float = 0.2) -> dict[str, Any]:
    promote_enum = (sorted(pool) + ["none"]) if trigger else ["none"]
    demote_enum = (sorted(active) + ["none"]) if trigger else ["none"]
    props: dict[str, Any] = {
        "context_tags": {"type": "array", "items": {"type": "string", "enum": list(CONTEXT_TAGS)}, "maxItems": 4},
        "macro_policy": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"strategy": {"type": "string", "enum": sorted(active)},
                                     "weight": {"type": "number", "minimum": 0, "maximum": 1}},
                      "required": ["strategy", "weight"], "additionalProperties": False},
            "minItems": 1,
        },
        "mutation": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"from": {"type": "string", "enum": sorted(active)},
                                     "to": {"type": "string", "enum": sorted(active)},
                                     "rate": {"type": "number", "minimum": 0, "maximum": round(float(rate_max), 4)}},
                      "required": ["from", "to", "rate"], "additionalProperties": False},
            "maxItems": 6,
        },
        "promote": {"type": "string", "enum": promote_enum},
        "demote": {"type": "string", "enum": demote_enum},
        "rationale": {"type": "string", "maxLength": 300},
    }
    required = ["context_tags", "macro_policy", "mutation", "promote", "demote", "rationale"]
    if theta_mutation and trigger:
        props["theta_mutation"] = {
            "type": "object",
            "properties": {
                "base": {"type": "string", "enum": sorted(set(active) | set(pool)) + ["none"]},
                "changes": {"type": "object",
                            "properties": {k: {"type": "number"} for k in
                                           ("c_star", "a_r", "h", "kappa", "sigma", "delta", "phi", "rho_cred", "psi")},
                            "additionalProperties": False},
            },
            "required": ["base", "changes"], "additionalProperties": False,
        }
        required.append("theta_mutation")
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def user_prompt(summary: dict[str, Any]) -> str:
    instructions = ("Controller record for this stage (JSON). Produce the controller output for this stage. "
                    + ("This IS a library-trigger stage: you may promote one POOL strategy and/or demote one ACTIVE strategy."
                       if summary.get("trigger") else "This is not a library-trigger stage: promote and demote must be \"none\"."))
    if summary.get("theta_mutation_enabled") and summary.get("trigger"):
        instructions += (" You may also propose theta_mutation: a parameter variant of one strategy (base id and the "
                         "changed theta fields); it is projected into the feasible set and added to the pool. Use "
                         "base \"none\" for no variant.")
    return instructions + "\n" + json.dumps(summary, sort_keys=True, separators=(",", ":"))
