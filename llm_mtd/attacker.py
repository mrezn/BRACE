"""Adaptive attacker population (Section 3.1.1, Table 2).

Each attacker class A_i is parameterised by Theta_Ai = (pi, omega_A, rho_A, tau_BR, C_switch):
  pi        capability, enters beta_y (Eq. 5) and therefore theta_xy and SAL;
  omega_A   bounded rationality in the fitness map (Eq. 18);
  rho_A     exploration share (uniform) in action and path choice;
  tau_BR    inverse temperature: concentration on high-utility strategies;
  C_switch  cost added to AC when the attacker changes strategy or path.

The attacker keeps a population p(k) over G_A = {GA1, GA2, GA3} and, in the
dual-path scenario, a mixture s(k) over entry paths {P1, P2}. Both evolve by
replicator dynamics with their own learning rates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .game import apply_floor, fitness, normalize_payoff, replicator
from .strategies import ATTACK_IDS


@dataclass
class AttackerClass:
    name: str
    pi: float
    omega_A: float
    rho_A: float
    tau_BR: float
    C_switch: float

    @classmethod
    def from_config(cls, name: str, cfg: dict) -> "AttackerClass":
        return cls(name=name, **{k: float(v) for k, v in cfg.items()})


class Attacker:
    def __init__(self, klass: AttackerClass, paths: Sequence[str], game_cfg: dict):
        self.klass = klass
        self.ids = list(ATTACK_IDS)
        self.p = np.full(len(self.ids), 1.0 / len(self.ids))
        self.paths = list(paths)
        self.s = np.full(len(self.paths), 1.0 / len(self.paths))
        self.eta = float(game_cfg["eta_A"])
        self.eta_path = float(game_cfg["eta_path"])
        self.mode = str(game_cfg["fitness_normalization"])
        self.temperature = float(game_cfg["fitness_temperature"])
        self.floor = float(game_cfg["population_floor"])
        self.prev_action: str | None = None
        self.prev_path: str | None = None

    # ---------------------------------------------------------------- actions
    def action_distribution(self, f_A: np.ndarray) -> np.ndarray:
        """(1 - rho) * logit-tilted population + rho * uniform."""
        f = np.asarray(f_A, dtype=float).copy()
        if self.prev_action is not None:
            f = f - self.klass.C_switch * np.array([a != self.prev_action for a in self.ids], dtype=float)
        fhat = normalize_payoff(f, self.p, self.mode, self.temperature)
        tilt = self.p * np.exp(self.klass.tau_BR * (fhat - fhat.max()))
        tilt = tilt / tilt.sum()
        return (1.0 - self.klass.rho_A) * tilt + self.klass.rho_A / len(self.ids)

    def sample_action(self, f_A: np.ndarray, rng: np.random.Generator) -> tuple[str, bool, np.ndarray]:
        dist = self.action_distribution(f_A)
        action = self.ids[int(rng.choice(len(self.ids), p=dist))]
        switched = self.prev_action is not None and action != self.prev_action
        self.prev_action = action
        return action, switched, dist

    def choose_path(self, rng: np.random.Generator) -> tuple[str, bool]:
        dist = (1.0 - self.klass.rho_A) * self.s + self.klass.rho_A / len(self.paths)
        path = self.paths[int(rng.choice(len(self.paths), p=dist / dist.sum()))]
        switched = self.prev_path is not None and path != self.prev_path
        self.prev_path = path
        return path, switched

    # ---------------------------------------------------------------- learning
    def update(self, f_A: np.ndarray) -> None:
        F = fitness(f_A, self.klass.omega_A, self.p, self.mode, self.temperature)
        self.p = replicator(self.p, F, self.eta, self.floor)

    def update_paths(self, g_paths: np.ndarray, current_path: str | None) -> None:
        if len(self.paths) < 2:
            return
        g = np.asarray(g_paths, dtype=float).copy()
        if current_path is not None:
            g = g - self.klass.C_switch * np.array([p != current_path for p in self.paths], dtype=float)
        F = fitness(g, self.klass.omega_A, self.s, self.mode, self.temperature)
        self.s = replicator(self.s, F, self.eta_path, 0.02)

    def path_share(self, path: str) -> float:
        return float(self.s[self.paths.index(path)]) if path in self.paths else 0.0

    def population(self) -> dict[str, float]:
        return {a: float(v) for a, v in zip(self.ids, self.p)}

    def set_population(self, p: np.ndarray) -> None:
        self.p = apply_floor(p, self.floor)
