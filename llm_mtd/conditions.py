"""Experimental conditions: LLM-MTD, its ablations and the non-LLM baselines.

All conditions share the environment, the attacker, the seeds (common random
numbers) and the bounded controller; they differ only in which controller roles
are active.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    learning: bool = True        # replicator(-mutator) update of q(k), Eq. (29)
    policy: str | None = None    # None | "llm" | "rule"
    macro: bool = False          # role 1: macro policy sigma_LLM, Eq. (23)
    mutation: bool = False       # role 3: mutation matrix M_k, Eqs. (27)-(28)
    pool: str = "none"           # role 2: none | heuristic | policy (promotion / demotion)
    theta: bool = False          # extension: LLM mutates the parameter vector theta (Eq. 30 projection)

    @property
    def uses_llm(self) -> bool:
        return self.policy == "llm"


CONDITIONS: dict[str, Condition] = {c.name: c for c in (
    Condition("static_uniform", "Static MTD (uniform, fixed set)", learning=False),
    Condition("egt", "EGT only (lambda=0, M=I, fixed set)"),
    Condition("egt_pool", "EGT + heuristic pool", pool="heuristic"),
    Condition("rule_ctrl", "Rule controller (no LLM)", policy="rule", macro=True, mutation=True, pool="policy"),
    Condition("llm_macro", "LLM macro only", policy="llm", macro=True),
    Condition("llm_mtd_noexp", "LLM-MTD w/o expansion", policy="llm", macro=True, mutation=True),
    Condition("llm_mtd_nomut", "LLM-MTD w/o mutation", policy="llm", macro=True, pool="policy"),
    Condition("llm_mtd", "LLM-MTD (full)", policy="llm", macro=True, mutation=True, pool="policy"),
    Condition("llm_mtd_theta", "LLM-MTD + theta mutation", policy="llm", macro=True, mutation=True, pool="policy", theta=True),
)}


def get_condition(name: str) -> Condition:
    if name not in CONDITIONS:
        raise KeyError(f"unknown condition {name!r}; choose from {sorted(CONDITIONS)}")
    return CONDITIONS[name]
