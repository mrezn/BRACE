"""Episode loop of LLM-MTD on the edge-cloud system (Section 4.1).

One run = (condition, model, scenario, attacker class, trial). Each episode k:

 1. the attacker chooses an entry path (at campaign start) and the security state S_k is set;
 2. robust payoff matrices a_ij(S_k), b_ij(S_k) are built for G_A x active set (Eq. 14);
 3. the controller (LLM / rule) receives zeta_k and H_k and returns (L_k, sigma, M, pool decision);
 4. T_q: trust region + blend -> q_bar(k) (Eqs. 23, 31);
 5. both players act (attacker: logit-tilted population; defender: sample from q_bar);
 6. the environment samples b_i(t), r_ij(t), the outcome and the detection; all metrics are recorded;
 7. replicator-mutator update of q (Eqs. 24-29) and replicator update of p and of the path mixture;
 8. T_I on trigger episodes: promotion / demotion / budget (Section 3.5);
 9. state transition along the attack path (S1 -> S2 on success, eviction resets the foothold).
"""

from __future__ import annotations

import hashlib
from collections import deque
from typing import Any

import numpy as np

from . import game
from .attacker import Attacker, AttackerClass
from .conditions import Condition
from .controller import BoundedController, DefenderState, PoolEvent
from .environment.security import SecurityModel
from .environment.topology import NODE_LAYER
from .llm.parser import LLMDecision
from .llm.policy import ControllerPolicy
from .strategies import ATTACK_IDS, ATTACK_STRATEGIES, BASE_DEFENSE_IDS, PATHS, STATES, library_copy

ALERT_TEXT = {
    "GA1": "rate anomaly: burst of malformed API requests / oversized payloads on {target}",
    "GA2": "integrity alert: bulk delete / encrypt operations on data store {target}",
    "GA3": "scan alert: east-west probing and new lateral sessions from {foothold}",
}


def run_seed(base_seed: int, scenario: str, klass: str, trial: int) -> int:
    blob = f"{base_seed}|{scenario}|{klass}|{trial}".encode("utf-8")
    return int(hashlib.sha256(blob).hexdigest()[:12], 16)


def _streams(seed: int) -> dict[str, np.random.Generator]:
    names = ("env", "att", "def", "alerts")
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(c) for n, c in zip(names, children)}


def _inverse_cdf(weights: np.ndarray, u: float) -> int:
    cdf = np.cumsum(weights)
    return int(min(np.searchsorted(cdf, u * cdf[-1], side="right"), len(weights) - 1))


class Simulation:
    def __init__(self, cfg: dict[str, Any], condition: Condition, model: str, scenario: str, klass: str, trial: int,
                 episodes: int):
        self.cfg = cfg
        self.cond = condition
        if condition.uses_llm:
            self.model = f"mock:{model}" if cfg["llm"]["provider"] == "mock" else model
        else:
            self.model = "rule" if condition.policy == "rule" else "none"
        self.scenario = scenario
        self.klass_name = klass
        self.trial = trial
        self.episodes = int(episodes)
        self.seed = run_seed(int(cfg["seed"]), scenario, klass, trial)
        self.rng = _streams(self.seed)
        self.security = SecurityModel(cfg)
        self.ctrl = BoundedController(cfg, self.security)
        self.klass = AttackerClass.from_config(klass, cfg["attacker_classes"][klass])
        self.paths = list(cfg["scenarios"][scenario]["paths"])
        self.attacker = Attacker(self.klass, self.paths, cfg["game"])
        initial = [s for s in cfg["controller"]["initial_active"]]
        library = library_copy(cfg)
        self.dstate = DefenderState(library=library, active=list(initial),
                                    pool=[s for s in BASE_DEFENSE_IDS if s not in initial],
                                    q=np.full(len(initial), 1.0 / len(initial)))
        self.policy = ControllerPolicy(condition.policy, cfg, model, theta_mutation=condition.theta) if condition.policy else None
        g = cfg["game"]
        self.omega_D = float(g["omega_D"])
        self.eta_D = float(g["eta_D"])
        self.norm = str(g["fitness_normalization"])
        self.temp = float(g["fitness_temperature"])
        self.history: deque = deque(maxlen=int(cfg["llm"].get("history_window", 5)))
        self.recent: deque = deque(maxlen=5)
        self.alerts: deque = deque(maxlen=3)
        self.xi_recent: deque = deque(maxlen=5)
        self.events: list[PoolEvent] = []

    # ----------------------------------------------------------------- helpers
    def _summary(self, k: int, sid: str, trigger: bool, A: np.ndarray, B: np.ndarray, grid, f_D: np.ndarray) -> dict[str, Any]:
        st = STATES[sid]
        p = self.attacker.p
        q = self.dstate.q
        defenses = self.dstate.defenses()
        fhat = game.normalize_payoff(f_D, q, self.norm, self.temp)
        sal = np.array([[m.SAL for m in row] for row in grid])
        xi = np.array([[m.xi_total for m in row] for row in grid])
        active = []
        for j, d in enumerate(defenses):
            m0 = grid[0][j]
            active.append({"id": d.id, "name": d.name, "q": round(float(q[j]), 3), "fitness": round(float(fhat[j]), 3),
                           "U_D": round(float(f_D[j]), 3), "SAL": round(float(p @ sal[:, j]), 3),
                           "xi": round(float(p @ xi[:, j]), 3), "DC": round(m0.DC, 3), "NC": round(m0.NC, 3)})
        recent = list(self.recent)
        summary = {
            "episode": k,
            "trigger": trigger,
            "theta_mutation_enabled": self.cond.theta,
            "state": {"id": sid, "path": st.path, "stage": st.stage, "description": st.description,
                      "target_node": st.target, "target_layer": NODE_LAYER[st.target], "foothold": st.foothold,
                      "credential_based": st.credential_based},
            "attacker": {"population": {a: round(float(v), 3) for a, v in zip(ATTACK_IDS, p)},
                         "dominant": ATTACK_IDS[int(np.argmax(p))]},
            "lateral": {"xi_expected": round(float(p @ xi @ q), 3), "xi_last": round(self.xi_recent[-1], 3) if self.xi_recent else 0.0,
                        "xi_recent": [round(v, 2) for v in self.xi_recent]},
            "context": {"alerts": list(self.alerts),
                        "detection_rate_recent": round(np.mean([r["detected"] for r in recent]), 2) if recent else 0.5,
                        "attack_success_rate_recent": round(np.mean([r["success"] for r in recent]), 2) if recent else 0.5,
                        "anomaly_score": round(recent[-1]["anomaly"], 2) if recent else 0.0},
            "active": active,
            "payoff_U_D": {a: {d.id: round(float(B[i, j]), 2) for j, d in enumerate(defenses)} for i, a in enumerate(ATTACK_IDS)},
            "pool": ([{"id": s, "name": self.dstate.library[s].name, "description": self.dstate.library[s].description,
                       "theta": self.dstate.library[s].short()} for s in self.dstate.pool] if trigger else []),
            "budget": {"max_active": self.ctrl.max_active, "active_now": len(self.dstate.active),
                       "demotion_candidates": self.ctrl.demotion_candidates(self.dstate, sid) if trigger else []},
            "history": list(self.history),
            "constraints": {"lambda": self.ctrl.lam, "epsilon_q": self.ctrl.eps, "mutation_max": self.ctrl.mutation_max},
        }
        if len(self.paths) > 1:
            summary["attacker"]["path_shares"] = {P: round(float(v), 3) for P, v in zip(self.paths, self.attacker.s)}
        return summary

    def _heuristic_promotion(self, sid: str, pi: float) -> str | None:
        """Model-based greedy promotion (egt_pool): best pool strategy by expected U_D against p(k)."""
        if not self.dstate.pool:
            return None
        p = self.attacker.p
        pool = [self.dstate.library[s] for s in self.dstate.pool]
        _, B_pool, _ = game.payoff_matrices(self.security, ATTACK_IDS, pool, sid, pi)
        _, B_act, _ = game.payoff_matrices(self.security, ATTACK_IDS, self.dstate.defenses(), sid, pi)
        f_pool, f_act = p @ B_pool, p @ B_act
        best = int(np.argmax(f_pool))
        return pool[best].id if f_pool[best] > float(np.min(f_act)) else None

    def _path_fitness(self, q_bar: np.ndarray, pi: float) -> np.ndarray:
        defenses = self.dstate.defenses()
        out = []
        for P in self.paths:
            vals = []
            for sid in PATHS[P]:
                A, _, _ = game.payoff_matrices(self.security, ATTACK_IDS, defenses, sid, pi)
                vals.append(float(self.attacker.p @ A @ q_bar))
            out.append(float(np.mean(vals)))
        return np.array(out)

    # -------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        cfg, cond = self.cfg, self.cond
        pi = self.klass.pi
        promote_every = int(cfg["controller"]["promote_every"])
        rows: list[dict[str, Any]] = []
        path, stage, new_campaign = None, 1, True
        for k in range(1, self.episodes + 1):
            path_switched = False
            if new_campaign:
                path, path_switched = self.attacker.choose_path(self.rng["att"])
                stage, new_campaign = 1, False
            sid = f"{path}.S{stage}"
            defenses = self.dstate.defenses()
            active = list(self.dstate.active)
            A, B, grid = game.payoff_matrices(self.security, ATTACK_IDS, defenses, sid, pi)
            p = self.attacker.p.copy()
            q = self.dstate.q.copy()
            f_D_pre = p @ B
            trigger = cond.pool != "none" and k % promote_every == 0

            # ---- controller (LLM / rule): Pi_LLM(H_k, x_k)
            decision: LLMDecision | None = None
            if self.policy is not None:
                decision = self.policy.decide(self._summary(k, sid, trigger, A, B, grid, f_D_pre), k)
            sigma = None
            if cond.macro and decision is not None and decision.sigma:
                sigma = np.array([decision.sigma.get(s, 0.0) for s in active], dtype=float)
                if sigma.sum() <= 0:
                    sigma = None
            mix = self.ctrl.effective_mixture(q, sigma)
            q_bar = mix["q_bar"]

            # ---- actions
            f_A = A @ q_bar                                                     # Eq. (24)
            a_id, att_switched, _ = self.attacker.sample_action(f_A, self.rng["att"])
            u = float(self.rng["def"].random())
            j = _inverse_cdf(q_bar, u)
            j_cf = _inverse_cdf(q, u)                                           # counterfactual without the LLM
            d = defenses[j]

            # ---- environment
            out = self.security.realize(a_id, d, sid, pi, self.rng["env"], switched=att_switched or path_switched,
                                        switch_cost=self.klass.C_switch)
            m = out["metrics"]
            sal_mat = np.array([[g.SAL for g in row] for row in grid])
            xi_mat = np.array([[g.xi_total for g in row] for row in grid])
            ea, ed = float(p @ A @ q_bar), float(p @ B @ q_bar)                 # Eqs. (34)-(35)
            ed_q, sal_q = float(p @ B @ q), float(p @ sal_mat @ q)
            sal_exp = float(p @ sal_mat @ q_bar)

            # ---- evolutionary updates
            f_D = p @ B                                                         # Eq. (25)
            F_D = game.fitness(f_D, self.omega_D, q_bar, self.norm, self.temp)  # Eq. (18)
            M = np.eye(len(active))
            if cond.mutation and decision is not None and decision.mutation:
                M = self.ctrl.mutation_matrix(active, decision.mutation)
            mut_mass = float(len(active) - np.trace(M))
            if cond.learning:
                self.ctrl.update_q(self.dstate, q_bar, F_D, M, self.eta_D)  # Eqs. (26)-(29)
            self.attacker.update(f_A)
            if len(self.paths) > 1:
                self.attacker.update_paths(self._path_fitness(q_bar, pi), path)

            # ---- library control T_I
            q_after = self.dstate.q_dict()
            self.ctrl.mark_low(self.dstate)
            events: list[PoolEvent] = []
            if trigger:
                if cond.pool == "policy" and decision is not None:
                    if cond.theta and decision.theta_mutation:
                        ev = self.ctrl.add_variant(self.dstate, k, sid, decision.theta_mutation["base"],
                                                   decision.theta_mutation["changes"],
                                                   float(cfg["controller"]["theta_mutation_max_rel"]),
                                                   int(cfg["controller"]["max_variants"]))
                        if ev:
                            events.append(ev)
                    source = "rule" if (decision.source == "rule" or not decision.ok) else (
                        "mock" if decision.source == "mock" else "llm")      # cached answers are LLM answers
                    events += self.ctrl.apply_pool(self.dstate, k, sid, decision.promote, decision.demote, source)
                elif cond.pool == "policy":
                    events += self.ctrl.apply_pool(self.dstate, k, sid, None, None, "rule")
                elif cond.pool == "heuristic":
                    events += self.ctrl.apply_pool(self.dstate, k, sid, self._heuristic_promotion(sid, pi), None, "heuristic")
            self.events += events

            # ---- transition along the attack path
            success, detected, evicted = out["success"], out["detected"], out["evicted"]
            if stage == 1:
                if success:
                    stage = 2
                else:
                    new_campaign = True
            else:
                if success or evicted:
                    new_campaign = True

            # ---- observations for the next prompt
            st = STATES[sid]
            if detected:
                shown = a_id if self.rng["alerts"].random() > 0.15 else str(self.rng["alerts"].choice(ATTACK_IDS))
                self.alerts.append(ALERT_TEXT[shown].format(target=st.target, foothold=st.foothold))
            anomaly = float(np.clip(0.25 + 0.5 * detected + 0.2 * success + self.rng["alerts"].normal(0, 0.05), 0, 1))
            self.recent.append({"success": success, "detected": detected, "anomaly": anomaly})
            self.xi_recent.append(m.xi_total)
            self.history.append({"k": k, "state": sid, "attack": a_id if detected else "unobserved", "defense": d.id,
                                 "success": success, "detected": detected, "SAL": round(m.SAL, 2), "DC": round(m.DC, 2),
                                 "xi": round(m.xi_total, 2)})

            row: dict[str, Any] = {
                "condition": cond.name, "model": self.model, "scenario": self.scenario, "attacker_class": self.klass_name,
                "trial": self.trial, "episode": k, "state": sid, "path": path, "stage": int(sid[-1]),
                "attack": a_id, "defense": d.id, "defense_cf": defenses[j_cf].id, "override": int(j != j_cf),
                "top_changed": int(int(np.argmax(q_bar)) != int(np.argmax(q))),
                "success": int(success), "attribute_hit": int(out["attribute_hit"]), "reach": int(out["reach"]),
                "detected": int(detected), "evicted": int(evicted),
                "SAL": m.SAL, "SAP": m.SAP, "U_A": m.U_A, "U_D": m.U_D, "AC": m.AC, "DC": m.DC, "ASSC": m.ASSC,
                "NC": m.NC, "AIC": m.AIC, "G_p": m.G_p, "R_alpha": m.R_alpha, "theta_xy": m.theta_bar,
                "theta_c": m.theta["c"], "theta_i": m.theta["i"], "theta_a": m.theta["a"], "beta_y": m.beta,
                "xi_total": m.xi_total, "xi_1": m.xi_by_hop[0], "xi_2": m.xi_by_hop[1] if len(m.xi_by_hop) > 1 else 0.0,
                "xi_3": m.xi_by_hop[2] if len(m.xi_by_hop) > 2 else 0.0, "P_det": m.P_det,
                "AC_T": m.AC_parts["T"], "AC_H": m.AC_parts["H"], "AC_K": m.AC_parts["K"], "AC_R": m.AC_parts["R"],
                "AC_D": m.AC_parts["D"], "switched": int(att_switched or path_switched),
                "EA_mean": ea, "ED_mean": ed, "SAL_exp": sal_exp, "xi_exp": float(p @ xi_mat @ q_bar),
                "dED_llm": ed - ed_q, "dSAL_llm": sal_exp - sal_q,
                "active_size": len(self.dstate.active), "pool_size": len(self.dstate.pool),
                "n_eff": game.effective_size(self.dstate.q), "active_set": "|".join(self.dstate.active),
                "events": ";".join(f"{e.kind}:{e.strategy}:{e.source}" for e in events),
                "trigger": int(trigger), "mut_mass": mut_mass,
                "sigma_dist": mix["sigma_raw_dist"], "lambda_hat": mix["lambda_hat"], "tr_clipped": int(mix["clipped"]),
                "qbar_eq_q": int(float(np.abs(q_bar - q).sum()) < 1e-9),
            }
            if decision is not None:
                row.update(llm_source=decision.source, llm_called=int(decision.called), llm_cache_hit=int(decision.cache_hit),
                           llm_ok=int(decision.ok), llm_latency_ms=decision.latency_ms, llm_tags="|".join(decision.tags),
                           llm_promote=decision.promote or "", llm_demote=decision.demote or "")
            for i, a in enumerate(ATTACK_IDS):
                row[f"p_{a}"] = float(self.attacker.p[i])
            for P in ("P1", "P2"):
                row[f"s_{P}"] = self.attacker.path_share(P) if len(self.paths) > 1 else float(P in self.paths)
            qbar_map = dict(zip(active, q_bar))
            for sid_ in self.dstate.library:
                row[f"q_{sid_}"] = float(q_after.get(sid_, 0.0))
                row[f"qbar_{sid_}"] = float(qbar_map.get(sid_, 0.0))
            rows.append(row)

        calls = list(self.policy.call_log) if self.policy else []
        if self.policy:
            self.policy.close()
        meta = {"seed": self.seed, "llm_calls": self.policy.calls if self.policy else 0,
                "llm_failures": self.policy.failures if self.policy else 0,
                "variants": {s: d.theta() for s, d in self.dstate.library.items() if d.parent}}
        return {"rows": rows, "events": [e.__dict__ for e in self.events], "calls": calls, "meta": meta}
