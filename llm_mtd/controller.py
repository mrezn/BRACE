"""Defender strategy space and bounded controllability (Sections 3.4-3.5).

The library G_D is split into an active set A_k (selectable, carries q(k)) and a
dormant pool P_k. The LLM output Pi_LLM(H_k, x_k) = (L_k, sigma, M) is applied
only through the bounded operator

  (q(k+1), I_{k+1}) = T(q(k), I_k, Pi_LLM) := (T_q(.), T_I(.))           Eq. (32)

T_q: trust region ||sigma - q||_1 <= eps_q (Eq. 31), blend with lambda (Eq. 23),
     row-bounded mutation matrix (Eq. 27), replicator-mutator (Eqs. 26-29).
T_I: at most one promotion and one demotion per trigger, |I_k| <= B_act, a
     promoted strategy enters with q = q_new_init; strategies are marked for
     demotion when q < demote_q_min for demote_patience episodes or DC > DC_max;
     every strategy (and every LLM-generated variant) must lie in Omega(S_k),
     Eq. (30).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import game
from .environment.security import SecurityModel
from .strategies import NUMERIC_THETA, THETA_BOUNDS, DefenseStrategy, make_variant


@dataclass
class PoolEvent:
    episode: int
    kind: str          # promote | demote | swap_out | variant | reject
    strategy: str
    source: str        # llm | rule | heuristic | budget
    detail: str = ""


@dataclass
class DefenderState:
    library: dict[str, DefenseStrategy]
    active: list[str]
    pool: list[str]
    q: np.ndarray
    low_counter: dict[str, int] = field(default_factory=dict)
    variants: int = 0

    def q_dict(self) -> dict[str, float]:
        return {sid: float(v) for sid, v in zip(self.active, self.q)}

    def defenses(self) -> list[DefenseStrategy]:
        return [self.library[s] for s in self.active]


class BoundedController:
    def __init__(self, cfg: dict[str, Any], security: SecurityModel):
        c = cfg["controller"]
        self.cfg = c
        self.security = security
        self.lam = float(c["lambda"])
        self.eps = float(c["epsilon_q"])
        self.mutation_max = float(c["mutation_max"])
        self.max_active = int(c["max_active"])
        self.min_active = int(c["min_active"])
        self.q_new = float(c["q_new_init"])
        self.q_min = float(c["demote_q_min"])
        self.patience = int(c["demote_patience"])
        self.grace = int(c.get("demote_grace", 0))
        self.dc_max = float(c["dc_max"])
        self.nc_max = float(c["nc_max"])
        self.a_r_max = float(c["a_r_max"])
        self.c_star_max = float(c["c_star_max"])
        self.floor = float(cfg["game"]["population_floor"])

    # ------------------------------------------------------------ feasibility
    def feasible(self, d: DefenseStrategy, state_id: str) -> tuple[bool, str]:
        """Omega(S_k), Eq. (30)."""
        for key in NUMERIC_THETA:
            lo, hi = THETA_BOUNDS[key]
            value = float(getattr(d, key))
            if value < lo - 1e-9 or value > hi + 1e-9:
                return False, f"{key}={value:g} outside [{lo:g},{hi:g}]"
        if d.a_r > self.a_r_max + 1e-9:
            return False, f"a_r={d.a_r:g} > {self.a_r_max:g}"
        if d.c_star > self.c_star_max + 1e-9:
            return False, f"c*={d.c_star:g} > {self.c_star_max:g}"
        from .strategies import STATES
        assc, nc, aic = self.security.defense_cost(d, STATES[state_id])
        if assc + nc + aic > self.dc_max + 1e-9:
            return False, f"DC={assc + nc + aic:.2f} > {self.dc_max:g}"
        if nc > self.nc_max + 1e-9:
            return False, f"NC={nc:.2f} > {self.nc_max:g}"
        return True, ""

    def project_variant(self, base: DefenseStrategy, changes: dict[str, float], new_id: str, state_id: str,
                        max_rel: float) -> tuple[DefenseStrategy | None, str]:
        """Project an LLM-proposed theta into Omega(S_k): clip, then shrink toward the base until feasible."""
        clipped: dict[str, float] = {}
        for key, value in changes.items():
            if key not in NUMERIC_THETA:
                continue
            old = float(getattr(base, key))
            lo, hi = THETA_BOUNDS[key]
            span = max(abs(old) * max_rel, 0.1 * (hi - lo))
            clipped[key] = float(np.clip(float(value), max(lo, old - span), min(hi, old + span)))
        if key_changes_empty(base, clipped):
            return None, "no effective change"
        for shrink in (1.0, 0.75, 0.5, 0.25):
            trial = {k: round(float(getattr(base, k)) + shrink * (v - float(getattr(base, k))), 4) for k, v in clipped.items()}
            variant = make_variant(base, new_id, trial)
            ok, why = self.feasible(variant, state_id)
            if ok:
                return variant, f"shrink={shrink:g}"
        return None, why

    # ------------------------------------------------------------------- T_q
    def effective_mixture(self, q: np.ndarray, sigma: np.ndarray | None, lam: float | None = None) -> dict[str, Any]:
        """Trust region (Eq. 31) + blend (Eq. 23). Returns q_bar and diagnostics."""
        lam = self.lam if lam is None else lam
        if sigma is None or lam <= 0:
            return {"q_bar": q.copy(), "sigma_raw_dist": 0.0, "sigma_tr": None, "lambda_hat": 0.0, "clipped": False}
        sigma = game.apply_floor(sigma, 0.0)
        sigma_tr, dist = game.trust_region(sigma, q, self.eps)
        q_bar = game.blend(q, sigma_tr, lam)
        moved = float(np.abs(q_bar - q).sum())
        lam_hat = moved / dist if dist > 1e-12 else 0.0
        return {"q_bar": q_bar, "sigma_raw_dist": dist, "sigma_tr": sigma_tr, "lambda_hat": lam_hat,
                "clipped": dist > self.eps}

    def mutation_matrix(self, active: list[str], transitions: dict[tuple[str, str], float] | None) -> np.ndarray:
        n = len(active)
        M = np.eye(n)
        if not transitions:
            return M
        index = {sid: k for k, sid in enumerate(active)}
        raw = np.zeros((n, n))
        for (src, dst), rate in transitions.items():
            if src in index and dst in index and src != dst:
                raw[index[src], index[dst]] += max(float(rate), 0.0)
        return game.bound_mutation(raw, self.mutation_max)

    def update_q(self, state: DefenderState, q_bar: np.ndarray, F: np.ndarray, M: np.ndarray, eta: float) -> dict[str, Any]:
        q_next, q_tilde, q_mut = game.replicator_mutator(state.q, q_bar, F, M, eta, self.floor)
        state.q = q_next
        return {"q_tilde": q_tilde, "q_mut": q_mut}

    # ------------------------------------------------------------------- T_I
    def mark_low(self, state: DefenderState) -> None:
        for sid, value in zip(state.active, state.q):
            count = state.low_counter.get(sid, 0)
            if count < 0:                      # grace period of a newly promoted strategy
                state.low_counter[sid] = count + 1
            else:
                state.low_counter[sid] = count + 1 if value < self.q_min else 0

    def demotion_candidates(self, state: DefenderState, state_id: str) -> list[str]:
        from .strategies import STATES
        marked = []
        for sid in state.active:
            d = state.library[sid]
            assc, nc, aic = self.security.defense_cost(d, STATES[state_id])
            if state.low_counter.get(sid, 0) >= self.patience or assc + nc + aic > self.dc_max:
                marked.append(sid)
        q = state.q_dict()
        return sorted(marked, key=lambda s: q.get(s, 0.0))

    def _remove(self, state: DefenderState, sid: str) -> None:
        idx = state.active.index(sid)
        state.active.pop(idx)
        state.q = np.delete(state.q, idx)
        state.q = state.q / state.q.sum()
        state.pool.append(sid)
        state.low_counter.pop(sid, None)

    def _add(self, state: DefenderState, sid: str) -> None:
        state.pool.remove(sid)
        state.active.append(sid)
        state.q = np.append(state.q * (1.0 - self.q_new), self.q_new)
        state.low_counter[sid] = -self.grace

    def apply_pool(self, state: DefenderState, episode: int, state_id: str, promote: str | None, demote: str | None,
                   source: str, enforce_rules: bool = True) -> list[PoolEvent]:
        """T_I: at most one demotion and one promotion per trigger, |A| <= B_act."""
        events: list[PoolEvent] = []
        demoted = False
        if demote and demote in state.active and len(state.active) > self.min_active:
            self._remove(state, demote)
            events.append(PoolEvent(episode, "demote", demote, source))
            demoted = True
        if enforce_rules and not demoted:
            for cand in self.demotion_candidates(state, state_id):
                if cand != promote and len(state.active) > self.min_active:
                    self._remove(state, cand)
                    events.append(PoolEvent(episode, "demote", cand, "rule"))
                    demoted = True
                    break
        if promote and promote in state.pool:
            ok, why = self.feasible(state.library[promote], state_id)
            if not ok:
                events.append(PoolEvent(episode, "reject", promote, source, why))
            else:
                if len(state.active) >= self.max_active:
                    if demoted:
                        events.append(PoolEvent(episode, "reject", promote, "budget", "B_act reached"))
                        return events
                    q = state.q_dict()
                    weakest = min(state.active, key=lambda s: q[s])
                    self._remove(state, weakest)
                    events.append(PoolEvent(episode, "swap_out", weakest, "budget"))
                self._add(state, promote)
                events.append(PoolEvent(episode, "promote", promote, source))
        return events

    def add_variant(self, state: DefenderState, episode: int, state_id: str, base_id: str, changes: dict[str, float],
                    max_rel: float, max_variants: int) -> PoolEvent | None:
        if base_id not in state.library or state.variants >= max_variants:
            return None
        new_id = f"{base_id}v{state.variants + 1}"
        variant, why = self.project_variant(state.library[base_id], changes, new_id, state_id, max_rel)
        if variant is None:
            return PoolEvent(episode, "reject", new_id, "llm", f"theta mutation infeasible: {why}")
        signature = tuple(round(float(getattr(variant, k)), 4) for k in NUMERIC_THETA) + (variant.layers,)
        for other in state.library.values():
            if tuple(round(float(getattr(other, k)), 4) for k in NUMERIC_THETA) + (other.layers,) == signature:
                return PoolEvent(episode, "reject", new_id, "llm", f"duplicate of {other.id}")
        state.library[new_id] = variant
        state.pool.append(new_id)
        state.variants += 1
        return PoolEvent(episode, "variant", new_id, "llm", why + " " + str(variant.short()))


def key_changes_empty(base: DefenseStrategy, changes: dict[str, float]) -> bool:
    return all(abs(float(getattr(base, k)) - v) < 1e-9 for k, v in changes.items())
