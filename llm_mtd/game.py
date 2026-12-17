"""Evolutionary game (Section 2.2) and the LLM-augmented replicator-mutator (Sections 3.3-3.4).

  f_GAi = sum_j q_j a_ij ,  f_GDj = sum_i p_i b_ij                       Eqs. (16), (24), (25)
  F     = (1 - omega) + omega * f_hat                                     Eq. (18)
  p_dot = p (f - f_bar)  (discrete form with rate eta)                    Eq. (17)
  q_bar = (1 - lambda) q + lambda sigma_LLM                               Eq. (23)
  q_til_s = q_bar_s F_s / sum_r q_bar_r F_r                               Eq. (26)
  q_mut_j = sum_s q_til_s M_sj                                            Eq. (28)
  q(k+1) = (1 - eta) q + eta q_mut                                        Eq. (29)

The paper's payoffs are negative (U_A ~ -11, U_D ~ -5), while Eq. (26) needs
positive fitness. Payoffs are therefore mapped to f_hat in (0, 1) before
Eq. (18) (default: logistic around the population-average payoff, so equal
payoffs give equal fitness and the mixture can stay mixed).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .environment.security import PairMetrics, SecurityModel
from .strategies import DefenseStrategy


def payoff_matrices(security: SecurityModel, attack_ids: Sequence[str], defenses: Sequence[DefenseStrategy],
                    state_id: str, pi: float) -> tuple[np.ndarray, np.ndarray, list[list[PairMetrics]]]:
    """Robust payoff matrices a_ij = U_A, b_ij = U_D at state S_k (expected over the topology)."""
    grid = [[security.expected(a, d, state_id, pi) for d in defenses] for a in attack_ids]
    A = np.array([[m.U_A for m in row] for row in grid], dtype=float)
    B = np.array([[m.U_D for m in row] for row in grid], dtype=float)
    return A, B, grid


def normalize_payoff(f: np.ndarray, weights: np.ndarray, mode: str = "logistic", temperature: float = 0.5) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    if mode == "none":
        return f
    if mode == "minmax":
        span = float(f.max() - f.min())
        return np.full_like(f, 0.5) if span < 1e-12 else (f - f.min()) / span
    mean = float(np.dot(weights, f)) if weights is not None and np.sum(weights) > 0 else float(f.mean())
    return 1.0 / (1.0 + np.exp(-(f - mean) / max(temperature, 1e-9)))


def fitness(f: np.ndarray, omega: float, weights: np.ndarray, mode: str, temperature: float) -> np.ndarray:
    """Eq. (18): F = (1 - omega) + omega * f_hat."""
    return (1.0 - omega) + omega * normalize_payoff(f, weights, mode, temperature)


def apply_floor(x: np.ndarray, floor: float) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    total = x.sum()
    x = np.full_like(x, 1.0 / len(x)) if total <= 0 else x / total
    if floor > 0 and len(x) * floor < 1.0:
        x = np.maximum(x, floor)
        x = x / x.sum()
    return x


def trust_region(sigma: np.ndarray, q: np.ndarray, epsilon: float) -> tuple[np.ndarray, float]:
    """Eq. (31): limit ||sigma - q||_1 to epsilon by shrinking toward q. Returns (sigma', raw distance)."""
    delta = sigma - q
    dist = float(np.abs(delta).sum())
    if dist <= epsilon or dist <= 1e-12:
        return sigma.copy(), dist
    return q + delta * (epsilon / dist), dist


def blend(q: np.ndarray, sigma: np.ndarray, lam: float) -> np.ndarray:
    """Eq. (23)."""
    return apply_floor((1.0 - lam) * q + lam * sigma, 0.0)


def bound_mutation(M: np.ndarray, mutation_max: float) -> np.ndarray:
    """Make M row-stochastic with diagonal >= 1 - mutation_max (bounded controllability of Eq. 27)."""
    n = M.shape[0]
    out = np.zeros((n, n))
    for s in range(n):
        off = np.maximum(np.asarray(M[s], dtype=float).copy(), 0.0)
        off[s] = 0.0
        mass = off.sum()
        if mass > mutation_max:
            off *= mutation_max / mass
            mass = mutation_max
        out[s] = off
        out[s, s] = 1.0 - mass
    return out


def replicator_mutator(q: np.ndarray, q_bar: np.ndarray, F: np.ndarray, M: np.ndarray, eta: float,
                       floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eqs. (26), (28), (29). Returns (q_next, q_tilde, q_mut)."""
    num = q_bar * F
    q_tilde = num / num.sum() if num.sum() > 0 else np.full_like(q_bar, 1.0 / len(q_bar))
    q_mut = q_tilde @ M
    q_next = (1.0 - eta) * q + eta * q_mut
    return apply_floor(q_next, floor), q_tilde, q_mut


def replicator(p: np.ndarray, F: np.ndarray, eta: float, floor: float) -> np.ndarray:
    """Discrete replicator step for the attacker (Eq. 17 with fitness Eq. 18)."""
    num = p * F
    target = num / num.sum() if num.sum() > 0 else p
    return apply_floor((1.0 - eta) * p + eta * target, floor)


def effective_size(q: np.ndarray) -> float:
    """Inverse Simpson index 1 / sum q^2 (continuous size of the active mixture)."""
    q = np.asarray(q, dtype=float)
    return float(1.0 / np.sum(q ** 2)) if q.size else 0.0
