"""Security metrics and stage utilities (Section 2.1 of the paper).

For an attacker strategy G_Ai, a defender strategy G_Dj (parameter vector
theta_Dj, Eq. 19), a security state S_k and an attacker capability pi:

  beta_y   = (1 - e^{-x}) / (1 + e^{-x}),  x = c* a_r cov / pi_eff      Eq. (5)
  theta_xy = 1 - lambda_x beta_y                                          Eq. (6)
  SAL      = (1 + xi) C_r sum_x theta_xy W(C_x) R(C_x)                    Eq. (7)
  AC       = w_T T_c + w_H H_c + w_K K_c + w_R R_c + w_D D_c              Eq. (8)
  G_p      = beta_reg theta                                               Eq. (9)
  SAP      = (1 - xi) C_r sum_x [mu theta + (1 - theta)] (1 - W) R        Eq. (10)
  DC       = ASSC + NC + AIC                                              Eq. (11)
  NC       = SQ (1 - 1/(1 + e^{(a_r - k_s)/w}))                           Eq. (12)
  R_alpha  = alpha I                                                      Eq. (13)
  U_A = SAL - AC - G_p ;  U_D = SAP - DC (+/-) R_alpha                    Eq. (14)

Notes on the reading of the printed equations (documented in README):
* Eq. (5): the text states that beta_y *decreases* with pi, so pi divides the
  agility term (the extracted PDF shows c* a_r pi with ambiguous layout).
* Eq. (12): the text states that NC *increases* with a_r; the increasing
  logistic form is used, k_s is its midpoint and w its width.
* The non-hopping mechanisms of Eq. (19) (sigma, delta, phi, kappa) and the two
  strategy-specific intensities (rho_cred, psi) act on R_e(t) / xi, lambda_x,
  theta_a, pi and C_r respectively, as described in Section 3.1.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..strategies import ATTACK_STRATEGIES, ATTRIBUTES, STATES, AttackStrategy, DefenseStrategy, SecurityState
from .topology import LINKS, NODE_INDEX, NODE_LAYER, NODES, NUM_LINKS, LateralModel, Z, link_layers_in, reachable


@dataclass
class PairMetrics:
    """All quantities of one (G_Ai, G_Dj, S_k) pair."""

    beta: float
    theta: dict[str, float]
    theta_bar: float
    xi_by_hop: list[float]
    xi_total: float
    SAL: float
    SAP: float
    AC: float
    AC_parts: dict[str, float]
    G_p: float
    DC: float
    ASSC: float
    NC: float
    AIC: float
    R_alpha: float
    U_A: float
    U_D: float
    P_det: float
    pi_eff: float

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def logistic_beta(x: float) -> float:
    """(1 - e^{-x}) / (1 + e^{-x}) = tanh(x/2) in [0, 1) for x >= 0."""
    return math.tanh(max(x, 0.0) / 2.0)


class SecurityModel:
    def __init__(self, cfg: dict[str, Any]):
        env, util = cfg["environment"], cfg["utility"]
        self.env = env
        self.util = util
        self.eff = util["effects"]
        self.cost = util["cost"]
        self.lateral = LateralModel(float(env["gamma"]), int(env["z_max"]))
        self.detection = {x: float(env["detection"][x]) for x in ATTRIBUTES}
        self._cache: dict[tuple, tuple[PairMetrics, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._dc_cache: dict[tuple, tuple[float, float, float]] = {}
        self.base_presence = np.array([env["link_presence"][l.kind] for l in LINKS], dtype=float)
        self.base_exploit = np.array([env["exploitability"][l.kind] for l in LINKS], dtype=float)
        self.latent = np.array([l.kind == "latent" for l in LINKS])
        self.horizontal = np.array([l.horizontal for l in LINKS])
        self.node_avail = np.array([env["availability"][NODE_LAYER[n]] for n in NODES], dtype=float)

    # ------------------------------------------------------------ building blocks
    def coverage(self, defense: DefenseStrategy, layer: str) -> float:
        return 1.0 if layer in defense.layers else float(self.eff["coverage_off_layer"])

    def pi_effective(self, attack: AttackStrategy, defense: DefenseStrategy, state: SecurityState, pi: float) -> float:
        target_layer = NODE_LAYER[state.target]
        cov = self.coverage(defense, target_layer)
        value = pi * state.pi_mult.get(attack.id, 1.0)
        value *= 1.0 - float(self.eff["kappa_pi"]) * defense.kappa * cov
        if state.credential_based:
            value *= 1.0 - float(self.eff["cred_pi"]) * defense.rho_cred * cov
        return max(value, 1e-3)

    def beta(self, defense: DefenseStrategy, cov: float, pi_eff: float) -> float:
        return logistic_beta(defense.c_star * defense.a_r * cov / pi_eff)

    def defense_cost(self, defense: DefenseStrategy, state: SecurityState) -> tuple[float, float, float]:
        key = (defense, state.id)
        if key in self._dc_cache:
            return self._dc_cache[key]
        c = self.cost
        load = float(self.env["load_factor"][NODE_LAYER[state.target]])
        assc = c["assc_base"] + c["assc_rate"] * defense.c_star * defense.a_r
        logistic = 1.0 / (1.0 + math.exp(-(defense.a_r - c["k_s"]) / c["nc_width"]))
        nc = load * (c["SQ"] * logistic + c["nc_seg"] * defense.sigma + c["nc_rate_limit"] * defense.phi
                     + c["nc_failover"] * defense.psi + c["nc_cred"] * defense.rho_cred)
        aic = c["aic_base"] + c["aic_decoy"] * defense.delta + c["aic_telemetry"] * defense.h
        self._dc_cache[key] = (float(assc), float(nc), float(aic))
        return self._dc_cache[key]

    def link_node_probabilities(self, attack: AttackStrategy, defense: DefenseStrategy, state: SecurityState,
                                pi_eff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-link P[c_ij exploitable] (for xi), per-node P[b_i = 1], and per-link P[route usable]
        (link present and not invalidated by the MTD; used for attack-path progression)."""
        exploit = self.base_exploit.copy()
        if attack.recon:
            exploit = np.minimum(exploit * float(self.env["recon_gain"]), 1.0)
        if not (attack.recon and self.env.get("recon_latent", True)):
            exploit = np.where(self.latent, 0.0, exploit)
        beta_on = self.beta(defense, 1.0, pi_eff)
        beta_off = self.beta(defense, float(self.eff["coverage_off_layer"]), pi_eff)
        mult = np.ones(NUM_LINKS)
        for k, link in enumerate(LINKS):
            in_scope = link_layers_in(link, defense.layers)
            b = beta_on if in_scope else beta_off
            mult[k] *= 1.0 - float(self.eff["hop_edge"]) * defense.h * b
            if defense.sigma and in_scope:
                strength = 1.0 if link.horizontal else float(self.eff["seg_vertical"])
                mult[k] *= 1.0 - defense.sigma * strength
        p_edge = np.clip(self.base_presence * exploit * mult, 0.0, 1.0)
        route_on = np.where(self.latent, 1.0 if (attack.recon and self.env.get("recon_latent", True)) else 0.0, 1.0)
        p_route = np.clip(self.base_presence * route_on * mult, 0.0, 1.0)
        p_node = self.node_avail.copy()
        if defense.psi:
            target = NODE_INDEX[state.target]
            cov = self.coverage(defense, NODE_LAYER[state.target])
            p_node[target] *= 1.0 - defense.psi * cov
            foothold = NODE_INDEX[state.foothold]
            if foothold != target:
                p_node[foothold] *= 1.0 - 0.5 * defense.psi * self.coverage(defense, NODE_LAYER[state.foothold])
        return p_edge, p_node, p_route

    # ----------------------------------------------------------------- metrics
    def metrics(self, attack: AttackStrategy, defense: DefenseStrategy, state: SecurityState, pi: float,
                xi_by_hop: np.ndarray, pi_eff: float | None = None, switched: bool = False,
                switch_cost: float = 0.0) -> PairMetrics:
        u, eff = self.util, self.eff
        target_layer = NODE_LAYER[state.target]
        cov = self.coverage(defense, target_layer)
        if pi_eff is None:
            pi_eff = self.pi_effective(attack, defense, state, pi)
        beta = self.beta(defense, cov, pi_eff)
        decoy = float(eff["decoy_detection"]) * defense.delta * cov
        lam = {x: 1.0 - (1.0 - self.detection[x]) * (1.0 - decoy) for x in ATTRIBUTES}
        theta = {x: 1.0 - lam[x] * beta for x in ATTRIBUTES}                       # Eq. (6)
        rl = float(eff["rate_limit"].get(attack.id, 0.0)) * defense.phi * cov
        theta["a"] *= 1.0 - rl
        theta["i"] *= 1.0 - 0.5 * rl
        W = attack.weights
        theta_bar = sum(W[x] * theta[x] for x in ATTRIBUTES)

        node_cls = self.env["node_classes"][target_layer]
        C_r = float(node_cls["C_r"]) * (1.0 - float(eff["failover_cr"]) * defense.psi * cov)
        R = node_cls["R"]
        xi = float(np.sum(xi_by_hop))
        impact = state.impact.get(attack.id, 1.0)
        sal = (1.0 + xi) * C_r * impact * sum(theta[x] * W[x] * R[x] for x in ATTRIBUTES)       # Eq. (7)
        mu = float(u["mu"])
        spread = (1.0 - xi) if u.get("sap_spread_discount", "linear") == "linear" else 1.0 / (1.0 + xi)
        sap = spread * C_r * sum((mu * theta[x] + (1.0 - theta[x])) * (1.0 - W[x]) * R[x] for x in ATTRIBUTES)  # Eq. (10)

        # attacker cost, Eq. (8)
        lam_bar = sum(W[x] * lam[x] for x in ATTRIBUTES)
        p_det = min(attack.detectability * lam_bar, 1.0)
        p_attr = min(0.5 * p_det * (1.0 + defense.delta), 1.0)
        parts = {
            "T": attack.costs["T"] * (1.0 + 0.5 * beta) * (1.0 + 0.8 * rl),
            "H": attack.costs["H"] * (1.0 + 0.3 * defense.sigma),
            "K": attack.costs["K"] * (1.0 + 0.6 * defense.h + 0.4 * defense.kappa),
            "R": u["rho_det"] * p_det + u["rho_attr"] * p_attr + u["rho_reg"] * theta_bar,
            "D": attack.costs["D"] * (1.0 + defense.delta),
        }
        w = u["ac_weights"]
        ac = sum(w[k] * parts[k] for k in parts) + (switch_cost if switched else 0.0)
        g_p = float(u["beta_reg"]) * theta_bar                                        # Eq. (9)

        assc, nc, aic = self.defense_cost(defense, state)
        dc = assc + nc + aic                                                          # Eq. (11)
        info = float(u["info_base"]) + float(u["info_decoy"]) * defense.delta * cov
        r_alpha = float(u["alpha"]) * info                                            # Eq. (13)
        u_a = sal - ac - g_p                                                          # Eq. (14)
        u_d = sap - dc + float(u.get("r_alpha_sign", 1)) * r_alpha
        return PairMetrics(beta=beta, theta=theta, theta_bar=theta_bar, xi_by_hop=[float(v) for v in xi_by_hop],
                           xi_total=xi, SAL=sal, SAP=sap, AC=ac, AC_parts=parts, G_p=g_p, DC=dc, ASSC=assc, NC=nc,
                           AIC=aic, R_alpha=r_alpha, U_A=u_a, U_D=u_d, P_det=p_det, pi_eff=pi_eff)

    def expected(self, attack_id: str, defense: DefenseStrategy, state_id: str, pi: float) -> PairMetrics:
        """Robust (expected over b_i(t), r_ij(t)) metrics used in the payoff matrices a_ij, b_ij."""
        key = (attack_id, defense, state_id, round(pi, 6))
        hit = self._cache.get(key)
        if hit is not None:
            return hit[0]
        attack, state = ATTACK_STRATEGIES[attack_id], STATES[state_id]
        pi_eff = self.pi_effective(attack, defense, state, pi)
        p_edge, p_node, p_route = self.link_node_probabilities(attack, defense, state, pi_eff)
        xi = self.lateral.xi(state.foothold, p_edge, p_node)
        m = self.metrics(attack, defense, state, pi, xi, pi_eff=pi_eff)
        self._cache[key] = (m, p_edge, p_node, p_route)
        return m

    def realize(self, attack_id: str, defense: DefenseStrategy, state_id: str, pi: float, rng: np.random.Generator,
                switched: bool = False, switch_cost: float = 0.0) -> dict[str, Any]:
        """Sample b_i(t), r_ij(t), the attack outcome and the detection for one episode.

        The stage succeeds when the attribute attack succeeds (prob. theta_bar, Eq. 6) AND the attacker can
        reach its next objective over the realised topology: at S1 a route from the S1 foothold to the S2
        foothold, at S2 a route to the (active) target node. MTD link invalidation, micro-segmentation and
        failover therefore also slow down the progression along the attack path.
        """
        attack, state = ATTACK_STRATEGIES[attack_id], STATES[state_id]
        self.expected(attack_id, defense, state_id, pi)
        _, p_edge, p_node, p_route = self._cache[(attack_id, defense, state_id, round(pi, 6))]
        u_links = rng.random(NUM_LINKS)
        present = u_links < p_edge
        route = u_links < p_route            # coupled draw: an exploitable link is also routable
        nodes_on = rng.random(Z) < p_node
        xi = self.lateral.xi(state.foothold, present.astype(float), nodes_on.astype(float))
        m = self.metrics(attack, defense, state, pi, xi, switched=switched, switch_cost=switch_cost)
        if state.stage == 1:
            nxt = STATES[f"{state.path}.S2"].foothold
            reach = reachable(state.foothold, nxt, route, nodes_on, int(self.env["z_max"]))
        else:
            reach = reachable(state.foothold, state.target, route, nodes_on, int(self.env["z_max"]))
        hit = bool(rng.random() < m.theta_bar)
        success = hit and reach
        detected = bool(rng.random() < m.P_det)
        evicted = bool((not success) and rng.random() < m.beta)
        return {"metrics": m, "success": success, "attribute_hit": hit, "reach": reach, "detected": detected,
                "evicted": evicted, "links_present": present, "nodes_on": nodes_on}
