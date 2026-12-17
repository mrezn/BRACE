"""Unit tests of the environment, the security metrics, the game and the controller."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from llm_mtd import game
from llm_mtd.config import load_config
from llm_mtd.controller import BoundedController, DefenderState
from llm_mtd.environment.security import SecurityModel, logistic_beta
from llm_mtd.environment.topology import LINKS, NODE_INDEX, NODES, Z, PathTable, reachable
from llm_mtd.strategies import ATTACK_IDS, ATTACK_STRATEGIES, BASE_DEFENSE_IDS, DEFENSE_LIBRARY, STATES, library_copy


@pytest.fixture(scope="module")
def cfg():
    return load_config(overrides=["llm.provider=mock"])


@pytest.fixture(scope="module")
def sm(cfg):
    return SecurityModel(cfg)


# ------------------------------------------------------------------ Eqs. (1)-(4), (33)
def test_paths_are_simple_and_bounded():
    table = PathTable("es3", 3)
    assert table.length.max() <= 3 and table.length.min() >= 1
    for edges, nodes, length in zip(table.edges, table.nodes, table.length):
        visited = [NODE_INDEX["es3"]] + [n for n in nodes[:length]]
        assert len(set(visited)) == len(visited), "path repeats a node"
        assert all(e >= 0 for e in edges[:length]) and all(e == -1 for e in edges[length:])


def test_expected_xi_matches_monte_carlo(sm):
    attack, defense, state = ATTACK_STRATEGIES["GA3"], DEFENSE_LIBRARY["GD1"], STATES["P1.S2"]
    pi_eff = sm.pi_effective(attack, defense, state, 0.8)
    p_edge, p_node, _ = sm.link_node_probabilities(attack, defense, state, pi_eff)
    exact = sm.lateral.xi(state.foothold, p_edge, p_node).sum()
    rng = np.random.default_rng(1)
    samples = [sm.lateral.xi(state.foothold, (rng.random(len(LINKS)) < p_edge).astype(float),
                             (rng.random(Z) < p_node).astype(float)).sum() for _ in range(6000)]
    assert abs(np.mean(samples) - exact) < 0.05 * max(exact, 0.1)


def test_xi_zero_when_foothold_inactive(sm):
    p_edge = np.ones(len(LINKS))
    p_node = np.ones(Z)
    p_node[NODE_INDEX["msen2"]] = 0.0
    assert sm.lateral.xi("msen2", p_edge, p_node).sum() == 0.0


def test_xi_first_hop_counts_neighbours(sm):
    p_edge, p_node = np.ones(len(LINKS)), np.ones(Z)
    degree = sum(1 for link in LINKS if "msen2" in (link.a, link.b))
    assert math.isclose(sm.lateral.xi("msen2", p_edge, p_node)[0], 0.6 * degree)   # Eq. (3)


def test_reachability():
    present, on = np.ones(len(LINKS), dtype=bool), np.ones(Z, dtype=bool)
    assert reachable("msen2", "es3", present, on, 3)
    assert not reachable("msen2", "c_store", np.zeros(len(LINKS), dtype=bool), on, 3)
    on2 = on.copy()
    on2[NODE_INDEX["es3"]] = False
    assert not reachable("msen2", "es3", present, on2, 3)


# ------------------------------------------------------------------ Eqs. (5)-(14)
def test_beta_monotonicity():
    assert logistic_beta(0.0) == 0.0
    assert logistic_beta(1.0) < logistic_beta(2.0) < 1.0
    assert math.isclose(logistic_beta(1.0), (1 - math.exp(-1)) / (1 + math.exp(-1)))


def test_beta_decreases_with_capability(sm):
    d, s = DEFENSE_LIBRARY["GD2"], STATES["P1.S2"]
    assert sm.expected("GA1", d, s.id, 0.7).beta > sm.expected("GA1", d, s.id, 0.9).beta


def test_theta_and_sal_formula(sm, cfg):
    d, s, a = DEFENSE_LIBRARY["GD1"], STATES["P1.S2"], ATTACK_STRATEGIES["GA2"]
    m = sm.expected("GA2", d, s.id, 0.8)
    lam = cfg["environment"]["detection"]
    for x in ("c", "i", "a"):
        assert math.isclose(m.theta[x], 1 - lam[x] * m.beta, rel_tol=1e-9)          # Eq. (6), no decoy / rate limit
    node = cfg["environment"]["node_classes"]["vm"]
    expected = (1 + m.xi_total) * node["C_r"] * s.impact["GA2"] * sum(m.theta[x] * a.weights[x] * node["R"][x] for x in "cia")
    assert math.isclose(m.SAL, expected, rel_tol=1e-9)                               # Eq. (7)
    assert math.isclose(m.DC, m.ASSC + m.NC + m.AIC, rel_tol=1e-12)                  # Eq. (11)
    assert math.isclose(m.U_A, m.SAL - m.AC - m.G_p, rel_tol=1e-12)                  # Eq. (14)
    assert math.isclose(m.U_D, m.SAP - m.DC + m.R_alpha, rel_tol=1e-12)


def test_nc_increases_with_rate(sm):
    s = STATES["P1.S2"]
    base = DEFENSE_LIBRARY["GD1"]
    slow, fast = replace(base, a_r=0.1), replace(base, a_r=0.5)
    assert sm.defense_cost(fast, s)[1] > sm.defense_cost(slow, s)[1]                 # Eq. (12)


def test_mechanisms_have_their_intended_effect(sm):
    s = "P1.S2"
    seg, hop = DEFENSE_LIBRARY["GD4"], DEFENSE_LIBRARY["GD1"]
    assert sm.expected("GA3", seg, s, 0.8).xi_total < sm.expected("GA3", replace(seg, sigma=0.0), s, 0.8).xi_total
    rl = DEFENSE_LIBRARY["GD6"]
    assert sm.expected("GA1", rl, "P2.S1", 0.8).theta["a"] < sm.expected("GA1", replace(rl, phi=0.0), "P2.S1", 0.8).theta["a"]
    cred = DEFENSE_LIBRARY["GD7"]
    assert sm.expected("GA1", cred, "P2.S1", 0.8).theta_bar < sm.expected("GA1", replace(cred, rho_cred=0.0), "P2.S1", 0.8).theta_bar
    assert sm.expected("GA1", hop, s, 0.8).beta > sm.expected("GA1", replace(hop, c_star=1), s, 0.8).beta


# ------------------------------------------------------------------ game, Eqs. (16)-(29)
def test_replicator_mutator_reduces_to_replicator():
    q = np.array([0.5, 0.3, 0.2])
    F = np.array([1.0, 0.6, 0.2])
    q1, q_tilde, _ = game.replicator_mutator(q, q, F, np.eye(3), 0.25, 0.0)
    target = q * F / (q * F).sum()
    assert np.allclose(q_tilde, target)
    assert np.allclose(q1, 0.75 * q + 0.25 * target)
    assert np.allclose(game.replicator(q, F, 0.25, 0.0), q1)


def test_bound_mutation_is_row_stochastic():
    M = game.bound_mutation(np.array([[0, 0.5, 0.5], [0.01, 0, 0], [0, 0, 0]]), 0.1)
    assert np.allclose(M.sum(axis=1), 1.0)
    assert (np.diag(M) >= 0.9 - 1e-12).all()


def test_trust_region_and_blend():
    q = np.array([0.6, 0.3, 0.1])
    sigma = np.array([0.0, 0.0, 1.0])
    s_tr, dist = game.trust_region(sigma, q, 0.3)
    assert math.isclose(dist, 1.8)
    assert math.isclose(np.abs(s_tr - q).sum(), 0.3)                                  # Eq. (31)
    q_bar = game.blend(q, s_tr, 0.3)
    assert math.isclose(q_bar.sum(), 1.0) and math.isclose(np.abs(q_bar - q).sum(), 0.09)


def test_fitness_positive_and_ordered():
    f = np.array([-5.0, -4.0, -6.0])
    F = game.fitness(f, 0.8, np.ones(3) / 3, "logistic", 1.0)
    assert (F > 0).all() and F[1] > F[0] > F[2]
    assert np.allclose(game.fitness(f, 0.0, np.ones(3) / 3, "logistic", 1.0), 1.0)    # omega = 0: payoff-insensitive


# ------------------------------------------------------------------ controller, Eqs. (30)-(32)
def _state(active=("GD1", "GD2", "GD3")):
    return DefenderState(library=library_copy(), active=list(active),
                         pool=[s for s in BASE_DEFENSE_IDS if s not in active], q=np.full(len(active), 1 / len(active)))


def test_budget_and_single_moves(cfg, sm):
    ctrl = BoundedController(cfg, sm)
    st = _state(("GD1", "GD2", "GD3", "GD4", "GD5"))
    events = ctrl.apply_pool(st, 6, "P1.S1", "GD6", None, "llm")
    assert len(st.active) == 5 and "GD6" in st.active
    assert [e.kind for e in events] == ["swap_out", "promote"]
    assert math.isclose(st.q[st.active.index("GD6")], cfg["controller"]["q_new_init"])
    assert math.isclose(st.q.sum(), 1.0)


def test_demotion_rule_after_patience(cfg, sm):
    ctrl = BoundedController(cfg, sm)
    st = _state(("GD1", "GD2", "GD3"))
    st.q = np.array([0.02, 0.49, 0.49])
    for _ in range(cfg["controller"]["demote_patience"]):
        ctrl.mark_low(st)
    assert ctrl.demotion_candidates(st, "P1.S1") == ["GD1"]
    events = ctrl.apply_pool(st, 6, "P1.S1", None, None, "llm")
    assert [(e.kind, e.strategy, e.source) for e in events] == [("demote", "GD1", "rule")]


def test_promoted_strategy_has_grace_period(cfg, sm):
    ctrl = BoundedController(cfg, sm)
    st = _state(("GD1", "GD2", "GD3"))
    ctrl.apply_pool(st, 6, "P1.S1", "GD4", None, "llm")
    for _ in range(cfg["controller"]["demote_patience"] + 2):
        ctrl.mark_low(st)
    assert "GD4" not in ctrl.demotion_candidates(st, "P1.S1")


def test_feasible_set_rejects_expensive_variant(cfg, sm):
    ctrl = BoundedController(cfg, sm)
    too_costly = replace(DEFENSE_LIBRARY["GD8"], id="X", psi=0.9, sigma=0.9, phi=0.9, a_r=0.6, c_star=6)
    ok, why = ctrl.feasible(too_costly, "P1.S2")
    assert not ok and why
    st = _state()
    ev = ctrl.add_variant(st, 6, "P1.S2", "GD1", {"a_r": 5.0}, 0.5, 4)
    assert ev.kind == "variant" and st.library["GD1v1"].a_r <= cfg["controller"]["a_r_max"] + 1e-9
    assert "GD1v1" in st.pool


def test_payoff_matrix_shapes(sm):
    defs = [DEFENSE_LIBRARY[s] for s in ("GD1", "GD2", "GD3")]
    A, B, grid = game.payoff_matrices(sm, ATTACK_IDS, defs, "P2.S2", 0.85)
    assert A.shape == B.shape == (3, 3) and len(grid) == 3
    assert (A < 0).all()
