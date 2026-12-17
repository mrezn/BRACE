"""Four-layer edge-cloud topology (Fig. 2) and the lateral-spread coefficients.

Implements
  b_i(t)                         node activity,                       Eq. (1)
  c_ij(t) = r_ij(t) b_i(t) b_j(t) active lateral edge,                Eq. (2)
  xi_1, xi_z                     attenuated simple-path sums,          Eqs. (3)-(4)
  xi_total = sum_{z=1}^{z_max} xi_z                                    Eq. (33)

Because every node and edge appears at most once on a simple path and the
Bernoulli variables are independent, the expectation of xi_z over b_i(t) and
r_ij(t) is exact:  E[xi_z] = gamma^z * sum_paths prod_e p_e * prod_v p_v.
All simple paths up to z_max hops are enumerated once per foothold node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

# ----------------------------------------------------------------------- nodes
NODE_LAYER: dict[str, str] = {}
for _n in ("cctv1", "cctv2", "cctv3", "gsen1", "gsen2", "gsen3", "msen1", "msen2", "msen3"):
    NODE_LAYER[_n] = "sensor"
for _n in ("es1", "es2", "es3", "pu"):
    NODE_LAYER[_n] = "edge"
for _n in ("vm11", "vm12", "vm21", "vm22", "vm31", "vm32"):
    NODE_LAYER[_n] = "vm"
for _n in ("sdn", "sw"):
    NODE_LAYER[_n] = "control"
for _n in ("c_api", "c_store", "c_ml"):
    NODE_LAYER[_n] = "cloud"

NODES: tuple[str, ...] = tuple(NODE_LAYER)
NODE_INDEX = {n: k for k, n in enumerate(NODES)}
Z = len(NODES)

NODE_ROLE = {
    "cctv1": "CCTV camera", "cctv2": "CCTV camera", "cctv3": "CCTV camera",
    "gsen1": "general sensor", "gsen2": "general sensor", "gsen3": "general sensor",
    "msen1": "medical sensor", "msen2": "medical sensor", "msen3": "medical sensor",
    "es1": "edge sub-server", "es2": "edge sub-server", "es3": "edge sub-server", "pu": "edge processing unit",
    "vm11": "edge VM/microservice", "vm12": "edge VM/microservice", "vm21": "edge VM/microservice",
    "vm22": "edge VM/microservice", "vm31": "edge VM/microservice", "vm32": "edge VM/microservice",
    "sdn": "SDN controller", "sw": "SDN switch",
    "c_api": "cloud service front door / IAM", "c_store": "cloud durable storage", "c_ml": "cloud analytics / model training",
}


@dataclass(frozen=True)
class Link:
    a: str
    b: str
    kind: str        # horizontal_sensor | horizontal_edge | vertical | latent

    @property
    def horizontal(self) -> bool:
        return self.kind.startswith("horizontal") or self.kind == "latent"

    @property
    def layers(self) -> tuple[str, str]:
        return NODE_LAYER[self.a], NODE_LAYER[self.b]


def _links() -> list[Link]:
    links: list[Link] = []
    add = lambda a, b, kind: links.append(Link(a, b, kind))  # noqa: E731
    # horizontal communication in the sensor layer
    for group in (("cctv1", "cctv2", "cctv3"), ("gsen1", "gsen2", "gsen3"), ("msen1", "msen2", "msen3")):
        add(group[0], group[1], "horizontal_sensor")
        add(group[1], group[2], "horizontal_sensor")
    # sensors -> their edge sub-server (vertical)
    for sensor, server in (("cctv1", "es1"), ("cctv2", "es1"), ("cctv3", "es1"), ("gsen1", "es2"), ("gsen2", "es2"),
                           ("gsen3", "es2"), ("msen1", "es3"), ("msen2", "es3"), ("msen3", "es3")):
        add(sensor, server, "vertical")
    # edge sub-servers host VMs/microservices
    for server, vm in (("es1", "vm11"), ("es1", "vm12"), ("es2", "vm21"), ("es2", "vm22"), ("es3", "vm31"), ("es3", "vm32")):
        add(server, vm, "vertical")
    # horizontal communication in the edge layer (sub-servers, sidecars / shared backplane)
    add("es1", "es2", "horizontal_edge")
    add("es2", "es3", "horizontal_edge")
    add("vm11", "vm21", "horizontal_edge")
    add("vm21", "vm31", "horizontal_edge")
    add("es1", "pu", "horizontal_edge")
    add("es3", "pu", "horizontal_edge")
    # vertical communication edge <-> control <-> cloud
    add("pu", "sw", "vertical")
    add("es2", "sw", "vertical")
    add("sw", "sdn", "vertical")
    add("sw", "c_api", "vertical")
    add("c_api", "c_ml", "vertical")
    add("c_ml", "c_store", "vertical")
    add("c_api", "sdn", "vertical")
    # latent (shadow) links: misconfigurations that only reconnaissance (GA3) reveals
    for a, b in (("msen2", "gsen3"), ("gsen1", "cctv3"), ("vm32", "vm22"), ("vm12", "vm22"), ("vm31", "c_store"),
                 ("es3", "sdn"), ("c_api", "c_store")):
        add(a, b, "latent")
    return links


LINKS: tuple[Link, ...] = tuple(_links())
NUM_LINKS = len(LINKS)


def adjacency_matrix(present: np.ndarray | None = None, nodes_on: np.ndarray | None = None,
                     include_latent: bool = True) -> np.ndarray:
    """R_e(t) as a Z x Z 0/1 matrix (Eq. 2), optionally masked by c_ij(t)."""
    mat = np.zeros((Z, Z), dtype=int)
    for k, link in enumerate(LINKS):
        if link.kind == "latent" and not include_latent:
            continue
        if present is not None and not present[k]:
            continue
        i, j = NODE_INDEX[link.a], NODE_INDEX[link.b]
        if nodes_on is not None and not (nodes_on[i] and nodes_on[j]):
            continue
        mat[i, j] = mat[j, i] = 1
    return mat


# ------------------------------------------------------------- simple paths


class PathTable:
    """All simple paths of length 1..z_max from one foothold node (Eq. 4)."""

    def __init__(self, foothold: str, z_max: int):
        self.foothold = foothold
        neighbours: dict[str, list[tuple[str, int]]] = {n: [] for n in NODES}
        for k, link in enumerate(LINKS):
            neighbours[link.a].append((link.b, k))
            neighbours[link.b].append((link.a, k))
        edge_rows: list[list[int]] = []
        node_rows: list[list[int]] = []
        lengths: list[int] = []

        def walk(node: str, visited: list[str], edges: list[int]) -> None:
            if edges:
                edge_rows.append(edges + [-1] * (z_max - len(edges)))
                node_rows.append([NODE_INDEX[v] for v in visited[1:]] + [-1] * (z_max - len(edges)))
                lengths.append(len(edges))
            if len(edges) == z_max:
                return
            for nxt, k in neighbours[node]:
                if nxt in visited:
                    continue
                walk(nxt, visited + [nxt], edges + [k])

        walk(foothold, [foothold], [])
        self.edges = np.array(edge_rows, dtype=int).reshape(-1, z_max)
        self.nodes = np.array(node_rows, dtype=int).reshape(-1, z_max)
        self.length = np.array(lengths, dtype=int)
        self.root = NODE_INDEX[foothold]

    def xi_by_hop(self, p_edge: np.ndarray, p_node: np.ndarray, gamma: float, z_max: int) -> np.ndarray:
        """Expected (or realised, for 0/1 inputs) xi_z for z = 1..z_max."""
        pe = np.append(p_edge, 1.0)   # index -1 -> neutral factor
        pv = np.append(p_node, 1.0)
        weight = np.prod(pe[self.edges], axis=1) * np.prod(pv[self.nodes], axis=1) * p_node[self.root]
        out = np.zeros(z_max)
        for z in range(1, z_max + 1):
            out[z - 1] = gamma ** z * float(weight[self.length == z].sum())
        return out


class LateralModel:
    """Caches path tables per foothold node."""

    def __init__(self, gamma: float, z_max: int):
        self.gamma = gamma
        self.z_max = z_max
        self._tables: dict[str, PathTable] = {}

    def table(self, foothold: str) -> PathTable:
        if foothold not in self._tables:
            self._tables[foothold] = PathTable(foothold, self.z_max)
        return self._tables[foothold]

    def xi(self, foothold: str, p_edge: np.ndarray, p_node: np.ndarray) -> np.ndarray:
        return self.table(foothold).xi_by_hop(p_edge, p_node, self.gamma, self.z_max)


def link_layers_in(link: Link, layers: Iterable[str]) -> bool:
    layer_set = set(layers)
    return NODE_LAYER[link.a] in layer_set or NODE_LAYER[link.b] in layer_set


def reachable(src: str, dst: str, present: np.ndarray, nodes_on: np.ndarray, max_hops: int) -> bool:
    """Is there a route src -> dst over present links and active nodes within max_hops? (BFS)"""
    if src == dst:
        return bool(nodes_on[NODE_INDEX[src]])
    s, t = NODE_INDEX[src], NODE_INDEX[dst]
    if not (nodes_on[s] and nodes_on[t]):
        return False
    adj: dict[int, list[int]] = {}
    for k, link in enumerate(LINKS):
        if present[k]:
            a, b = NODE_INDEX[link.a], NODE_INDEX[link.b]
            if nodes_on[a] and nodes_on[b]:
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
    frontier, seen = {s}, {s}
    for _ in range(max_hops):
        nxt = {v for u in frontier for v in adj.get(u, []) if v not in seen}
        if t in nxt:
            return True
        seen |= nxt
        frontier = nxt
        if not frontier:
            break
    return False
