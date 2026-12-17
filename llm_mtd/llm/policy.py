"""Pi_LLM(H_k, x_k) -> (L_k, sigma_LLM, M_k, library decision)   (Eq. 21)

Wraps a backend (Claude CLI / Anthropic API / Ollama) or the scripted rule
controller behind one ``decide(summary, episode)`` call, with answer caching,
a per-run call budget and a call log for latency / reliability statistics.
"""

from __future__ import annotations

import time
from typing import Any

from .cache import AnswerCache
from .client import LLMClient, LLMError
from .parser import LLMDecision, parse_decision
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, output_schema, user_prompt
from .rule_policy import rule_decision


def _bucket(x: float, edges: tuple[float, ...]) -> int:
    for k, edge in enumerate(edges):
        if x < edge:
            return k
    return len(edges)


def _round(x: float, step: float) -> float:
    return round(round(float(x) / step) * step, 4)


def discretize(summary: dict[str, Any], q_step: float = 0.1, p_step: float = 0.2) -> dict[str, Any]:
    """Cache key content: the situation, rounded so that near-identical stages share an answer."""
    att = summary["attacker"]
    return {
        "state": summary["state"]["id"],
        "trigger": bool(summary.get("trigger")),
        "theta": bool(summary.get("theta_mutation_enabled")),
        "p": {k: _round(v, p_step) for k, v in att["population"].items()},
        "s": {k: _round(v, p_step) for k, v in att.get("path_shares", {}).items()},
        "active": [(a["id"], _round(a["q"], q_step)) for a in sorted(summary["active"], key=lambda a: a["id"])],
        "rank": [a["id"] for a in sorted(summary["active"], key=lambda a: -a["fitness"])][:2],
        "pool": sorted(p["id"] for p in summary.get("pool", [])) if summary.get("trigger") else [],
        "xi": _bucket(float(summary["lateral"]["xi_expected"]), (0.5, 1.0, 2.0, 3.5)),
        "succ": _bucket(float(summary["context"]["attack_success_rate_recent"]), (0.34, 0.67)),
        "det": _bucket(float(summary["context"]["detection_rate_recent"]), (0.34, 0.67)),
        "demote": summary["budget"].get("demotion_candidates", [])[:1],
    }


class ControllerPolicy:
    def __init__(self, kind: str, cfg: dict[str, Any], model: str, theta_mutation: bool = False):
        self.kind = kind                       # "llm" | "rule"
        llm = cfg["llm"]
        self.provider = "mock" if kind == "rule" else str(llm["provider"])
        self.model = model if kind == "llm" else "rule"
        self.theta_mutation = theta_mutation
        self.call_every = max(int(llm.get("call_every", 1)), 1)
        self.max_calls = int(llm.get("max_calls_per_run", 100000))
        self.q_step = float(llm.get("cache_q_step", 0.1))
        self.p_step = float(llm.get("cache_p_step", 0.2))
        self.mutation_max = float(cfg["controller"].get("mutation_max", 0.1))
        self.cache = AnswerCache(llm.get("cache_path"), bool(llm.get("cache", True))) if kind == "llm" and self.provider != "mock" else AnswerCache(None, False)
        self.client: LLMClient | None = None
        if kind == "llm" and self.provider != "mock":
            self.client = LLMClient(self.provider, model, timeout_seconds=float(llm["timeout_seconds"]),
                                    max_retries=int(llm["max_retries"]), temperature=float(llm.get("temperature", 0.0)),
                                    effort=str(llm.get("effort") or "") if self.provider == "claude_cli" else "",
                                    base_url=str(llm.get("ollama_base_url", "http://127.0.0.1:11434")),
                                    rate_limit_max_wait=float(llm.get("rate_limit_max_wait_seconds", 10800)))
        self.calls = 0
        self.failures = 0
        self.consecutive_failures = 0
        self.max_consecutive = int(llm.get("max_consecutive_failures", 10))
        self.call_log: list[dict[str, Any]] = []
        self._last: LLMDecision | None = None

    # ----------------------------------------------------------------------
    def decide(self, summary: dict[str, Any], episode: int) -> LLMDecision:
        active = [a["id"] for a in summary["active"]]
        pool = [p["id"] for p in summary.get("pool", [])]
        trigger = bool(summary.get("trigger"))
        if self.kind == "rule" or self.provider == "mock":
            decision = rule_decision(summary)
            decision.source = "rule" if self.kind == "rule" else "mock"
            decision.model = self.model if self.kind == "rule" else f"mock:{self.model}"
            decision.called = self.kind != "rule"
            self._last = decision
            return decision
        if not trigger and self._last is not None and episode % self.call_every != 0:
            return self._reuse(active)
        situation = discretize(summary, self.q_step, self.p_step)
        if abs(self.mutation_max - 0.1) > 1e-9:      # the mutation budget changes the schema: separate cache entries
            situation["mut"] = round(self.mutation_max, 4)
        key = AnswerCache.make_key(PROMPT_VERSION, self.provider, self.model, situation)
        cached = self.cache.get(key)
        if cached is not None:
            decision = LLMDecision.from_json(cached)
            decision = self._restrict(decision, active, pool, trigger)
            decision.source, decision.cache_hit, decision.model = "cache", True, self.model
            self._last = decision
            self.call_log.append({"episode": episode, "cache_hit": True, "ok": True, "latency_ms": 0.0})
            return decision
        if self.calls >= self.max_calls:
            return LLMDecision(ok=False, error="call budget exhausted", source="fallback", model=self.model)
        self.calls += 1
        schema = output_schema(active, pool, trigger, self.theta_mutation, rate_max=max(0.2, self.mutation_max))
        self.client.json_schema = schema
        prompt = user_prompt(summary)
        started = time.monotonic()
        record: dict[str, Any] = {"episode": episode, "cache_hit": False, "prompt_chars": len(prompt)}
        try:
            response = self.client.complete(SYSTEM_PROMPT, prompt)
            record.update(latency_ms=response.latency_ms, resolved_model=response.resolved_model, usage=response.usage,
                          retries=response.retries)
            decision = parse_decision(response.raw_text, active, pool, trigger)
            decision.latency_ms = response.latency_ms
            record["raw"] = response.raw_text[:2000]
        except (LLMError, ValueError) as error:
            self.failures += 1
            self.consecutive_failures += 1
            if "authentication failed" in str(error).lower() or self.consecutive_failures >= self.max_consecutive:
                # abort the run (it is not saved and is retried on the next invocation) instead of
                # silently producing a run without LLM influence
                raise RuntimeError(f"LLM unavailable after {self.consecutive_failures} consecutive failures: {error}") from error
            record.update(ok=False, error=str(error)[:300], latency_ms=(time.monotonic() - started) * 1000.0)
            self.call_log.append(record)
            if self.failures <= 3 or self.failures % 50 == 0:
                print(f"[llm] failure #{self.failures} ({self.model}): {str(error)[:200]}", flush=True)
            return LLMDecision(ok=False, error=str(error)[:300], source="fallback", called=True, model=self.model,
                               latency_ms=record["latency_ms"])
        decision.called, decision.model = True, self.model
        self.consecutive_failures = 0 if decision.sigma is not None else self.consecutive_failures + 1
        record.update(ok=decision.sigma is not None, error=decision.error)
        self.call_log.append(record)
        if decision.sigma is not None:
            self.cache.put(key, decision.to_json())
            self._last = decision
        return decision

    # ----------------------------------------------------------------------
    @staticmethod
    def _restrict(decision: LLMDecision, active: list[str], pool: list[str], trigger: bool) -> LLMDecision:
        if decision.sigma:
            sigma = {k: float(decision.sigma.get(k, 0.0)) for k in active}
            total = sum(sigma.values())
            decision.sigma = {k: v / total for k, v in sigma.items()} if total > 0 else None
        decision.mutation = {(a, b): r for (a, b), r in decision.mutation.items() if a in active and b in active}
        if not trigger:
            decision.promote = decision.demote = None
            decision.theta_mutation = None
        else:
            decision.promote = decision.promote if decision.promote in pool else None
            decision.demote = decision.demote if decision.demote in active else None
        return decision

    def _reuse(self, active: list[str]) -> LLMDecision:
        last = self._last
        decision = LLMDecision(sigma=dict(last.sigma) if last.sigma else None, mutation=dict(last.mutation),
                               tags=list(last.tags), rationale=last.rationale, ok=last.ok, source="reuse", model=self.model)
        return self._restrict(decision, active, [], False)

    def close(self) -> None:
        self.cache.close()
