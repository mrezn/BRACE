"""Strategy spaces of the two players (Sections 3.1.1, 3.1.2 and 3.2 of the paper).

* Attacker: G_A = {GA1 Overflow, GA2 DestroyData, GA3 Recon+Lateral}, instantiated
  differently at each security state (path P1 / P2, state S1 / S2).
* Defender: library G_D = {GD1 ... GD8}; each strategy is a parameter vector
  theta_Dj = (c*, a_r, h, l, kappa, sigma, delta_decoy, phi)            (Eq. 19)
  plus two strategy-specific intensities that Eq. (19) cannot express on its
  own: rho_cred (GD7 credential/token rotation) and psi (GD8 failover).
  Both are zero for every other strategy.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
from typing import Any

ATTRIBUTES = ("c", "i", "a")
LAYERS = ("sensor", "edge", "vm", "control", "cloud")

# --------------------------------------------------------------------- attacker


@dataclass(frozen=True)
class AttackStrategy:
    id: str
    name: str
    description: str
    weights: dict[str, float]          # W_GAi(C_x), sums to 1
    costs: dict[str, float]            # base feature functions phi_r: T, H, K, D
    detectability: float               # scales P_det
    recon: bool = False                # GA3 enlarges R_e(t) (discovered links)


ATTACK_STRATEGIES: dict[str, AttackStrategy] = {
    "GA1": AttackStrategy(
        "GA1", "Overflow",
        "API abuse or buffer overflows on exposed interfaces; raises the weight on availability and integrity.",
        {"c": 0.10, "i": 0.35, "a": 0.55}, {"T": 1.00, "H": 0.80, "K": 0.70, "D": 0.80}, 0.60),
    "GA2": AttackStrategy(
        "GA2", "DestroyData",
        "Destructive data operations (mass deletion or encryption) on edge and cloud data stores.",
        {"c": 0.15, "i": 0.45, "a": 0.40}, {"T": 1.20, "H": 1.10, "K": 1.20, "D": 1.00}, 0.70),
    "GA3": AttackStrategy(
        "GA3", "Recon+Lateral",
        "Scanning and east-west movement to discover more targets; enlarges R_e(t) and the lateral spread xi.",
        {"c": 0.55, "i": 0.25, "a": 0.20}, {"T": 1.20, "H": 0.90, "K": 1.00, "D": 0.60}, 0.40, recon=True),
}
ATTACK_IDS = tuple(ATTACK_STRATEGIES)


@dataclass(frozen=True)
class SecurityState:
    """One security state S_k of an attack path (Fig. 3)."""

    id: str                 # e.g. "P1.S1"
    path: str
    stage: int              # 1 or 2
    foothold: str           # node i used as the origin of xi_z (Eq. 4)
    target: str             # node whose C_r / R(C_x) enter SAL and SAP
    description: str
    credential_based: bool  # GD7 (credential rotation) is effective here
    # State-dependent instantiation of each attack strategy:
    # pi multiplier and impact multiplier on the attribute damage.
    pi_mult: dict[str, float] = field(default_factory=dict)
    impact: dict[str, float] = field(default_factory=dict)


STATES: dict[str, SecurityState] = {
    "P1.S1": SecurityState(
        "P1.S1", "P1", 1, "msen2", "msen2",
        "Initial foothold on a vulnerable medical sensor (weak credentials / outdated firmware).",
        credential_based=False,
        pi_mult={"GA1": 1.00, "GA2": 0.85, "GA3": 1.05}, impact={"GA1": 1.00, "GA2": 0.45, "GA3": 0.80}),
    "P1.S2": SecurityState(
        "P1.S2", "P1", 2, "es3", "vm31",
        "Lateral move to the edge layer, privilege escalation, pivot to the target host container.",
        credential_based=False,
        pi_mult={"GA1": 0.95, "GA2": 1.00, "GA3": 1.00}, impact={"GA1": 1.00, "GA2": 1.50, "GA3": 0.80}),
    "P2.S1": SecurityState(
        "P2.S1", "P2", 1, "c_api", "c_api",
        "Credential harvesting (phishing / rogue AP); login to the cloud service and probing of control services.",
        credential_based=True,
        pi_mult={"GA1": 0.90, "GA2": 0.80, "GA3": 1.05}, impact={"GA1": 0.90, "GA2": 0.70, "GA3": 0.85}),
    "P2.S2": SecurityState(
        "P2.S2", "P2", 2, "c_ml", "c_store",
        "Escalation inside the target cloud service to reach the critical data store.",
        credential_based=True,
        pi_mult={"GA1": 0.85, "GA2": 1.00, "GA3": 0.95}, impact={"GA1": 0.90, "GA2": 1.60, "GA3": 0.80}),
}
PATHS = {"P1": ("P1.S1", "P1.S2"), "P2": ("P2.S1", "P2.S2")}
PATH_DESCRIPTIONS = {
    "P1": "Sensor-layer entry: sensor foothold -> edge server -> target VM/container.",
    "P2": "Cloud-layer entry: phished credentials -> cloud API -> critical cloud data store.",
}

# --------------------------------------------------------------------- defender


@dataclass(frozen=True)
class DefenseStrategy:
    id: str
    name: str
    description: str
    c_star: float           # resources reconfigured concurrently
    a_r: float              # reconfiguration rate
    h: float                # hop scope (fraction of affected subnets)
    layers: tuple[str, ...] # l_j, layers the strategy is applied to
    kappa: float = 0.0      # timing/schedule randomisation
    sigma: float = 0.0      # micro-segmentation strictness
    delta: float = 0.0      # decoy density
    phi: float = 0.0        # rate limiting / throttling strength
    rho_cred: float = 0.0   # credential / token rotation intensity (GD7)
    psi: float = 0.0        # failover / load-shedding intensity (GD8)
    parent: str = ""        # set for LLM-generated variants (theta mutation)

    def theta(self) -> dict[str, Any]:
        data = asdict(self)
        data["layers"] = list(self.layers)
        return data

    def short(self) -> dict[str, Any]:
        """Compact parameter summary for prompts."""
        out: dict[str, Any] = {"c_star": self.c_star, "a_r": self.a_r, "h": self.h, "layers": list(self.layers)}
        for key in ("kappa", "sigma", "delta", "phi", "rho_cred", "psi"):
            value = getattr(self, key)
            if value:
                out[key] = value
        return out


DEFENSE_LIBRARY: dict[str, DefenseStrategy] = {
    "GD1": DefenseStrategy("GD1", "IPHop", "Rotates virtual IPs and front-door endpoints on selected segments.",
                           c_star=3, a_r=0.30, h=0.50, layers=("edge", "vm"), kappa=0.10),
    "GD2": DefenseStrategy("GD2", "IP+ProtoHop", "Coordinated IP and protocol hopping; changes addressing and transport bindings together.",
                           c_star=4, a_r=0.35, h=0.70, layers=("edge", "vm", "control"), kappa=0.15),
    "GD3": DefenseStrategy("GD3", "TimeRand", "Randomises when address and policy changes occur (stochastic reconfiguration schedule).",
                           c_star=2, a_r=0.20, h=0.30, layers=("sensor", "edge", "vm", "control", "cloud"), kappa=0.60),
    "GD4": DefenseStrategy("GD4", "MicroSeg", "Dynamic micro-segmentation; removes admissible lateral edges from R_e(t) and lowers xi_z.",
                           c_star=2, a_r=0.10, h=0.20, layers=("sensor", "edge", "vm"), sigma=0.70),
    "GD5": DefenseStrategy("GD5", "Decoy", "Deploys decoy microservices, honeypot containers and dummy data stores.",
                           c_star=2, a_r=0.10, h=0.10, layers=("edge", "vm", "cloud"), delta=0.60),
    "GD6": DefenseStrategy("GD6", "RateLimit", "Adaptive rate limiting and request shaping on suspicious flows.",
                           c_star=1, a_r=0.05, h=0.00, layers=("edge", "vm", "cloud"), phi=0.70),
    "GD7": DefenseStrategy("GD7", "CredRotate", "Aggressive credential and token rotation with shortened session lifetimes.",
                           c_star=3, a_r=0.25, h=0.20, layers=("control", "cloud"), rho_cred=0.70),
    "GD8": DefenseStrategy("GD8", "EdgeFailover", "Controlled failover / relocation of edge workloads away from threatened nodes; lowers C_r but costs service quality.",
                           c_star=3, a_r=0.15, h=0.30, layers=("sensor", "edge", "vm"), psi=0.60),
}
BASE_DEFENSE_IDS = tuple(DEFENSE_LIBRARY)

NUMERIC_THETA = ("c_star", "a_r", "h", "kappa", "sigma", "delta", "phi", "rho_cred", "psi")
THETA_BOUNDS = {  # component-wise box [theta_lower, theta_upper] of Omega(S_k), Eq. (30)
    "c_star": (0.0, 6.0), "a_r": (0.0, 0.6), "h": (0.0, 1.0), "kappa": (0.0, 1.0), "sigma": (0.0, 0.95),
    "delta": (0.0, 0.9), "phi": (0.0, 0.9), "rho_cred": (0.0, 0.9), "psi": (0.0, 0.9),
}


def library_copy(cfg: dict[str, Any] | None = None) -> dict[str, DefenseStrategy]:
    """The defender library, with optional per-strategy overrides from ``cfg["defender_library"]``."""
    lib = dict(DEFENSE_LIBRARY)
    for sid, changes in ((cfg or {}).get("defender_library") or {}).items():
        if sid not in lib:
            raise KeyError(f"defender_library override for unknown strategy {sid!r}")
        kwargs = {}
        for key, value in (changes or {}).items():
            if key == "layers":
                kwargs["layers"] = tuple(value)
            elif key in NUMERIC_THETA:
                kwargs[key] = float(value)
            else:
                raise KeyError(f"unknown theta field {key!r} for {sid}")
        lib[sid] = replace(lib[sid], **kwargs)
    return lib


def make_variant(base: DefenseStrategy, new_id: str, changes: dict[str, float], name_suffix: str = "'") -> DefenseStrategy:
    kwargs = {k: float(v) for k, v in changes.items() if k in NUMERIC_THETA}
    return replace(base, id=new_id, name=base.name + name_suffix, parent=base.id,
                   description=f"Variant of {base.id} ({base.name}) with " +
                               ", ".join(f"{k}={v:g}" for k, v in sorted(kwargs.items())) + ". " + base.description,
                   **kwargs)


def strategy_catalog(defenses: dict[str, DefenseStrategy]) -> list[dict[str, Any]]:
    return [{"id": d.id, "name": d.name, "description": d.description, "theta": d.short()} for d in defenses.values()]


def attack_catalog() -> list[dict[str, Any]]:
    return [{"id": a.id, "name": a.name, "description": a.description, "attribute_weights": a.weights}
            for a in ATTACK_STRATEGIES.values()]


def deepcopy_lib(lib: dict[str, DefenseStrategy]) -> dict[str, DefenseStrategy]:
    return copy.copy(lib)
