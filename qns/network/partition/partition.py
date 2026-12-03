#    SimQN: a discrete-event simulator for the quantum networks
#    Copyright (C) 2021-2022 Lutong Chen, Jian Li, Kaiping Xue
#    University of Science and Technology of China, USTC.
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>.

import random
import math
from collections import defaultdict
from abc import ABC, abstractmethod
from typing import Dict, List

from qns.entity.node.node import QNode


class Partitioner(ABC):
    """
    Abstract class for partitioning a list of QNodes across MPI ranks.
    """

    @abstractmethod
    def partition(self, nodes: List[QNode], num_ranks: int) -> Dict[str, int]:
        """
        Partition QNodes across ranks.

        Args:
            nodes: the full list of QNodes in the topology
            num_ranks: total number of MPI processes (ranks)

        Returns:
            a mapping from node name to rank index
        """
        pass


class ManualPartitioner(Partitioner):
    """
    Partition QNodes using a manually specified mapping.
    """

    def __init__(self, mapping: Dict[str, int]):
        """
        Args:
            mapping: e.g. {"n0": 0, "n1": 1, "n2": 0}
        """
        self._mapping = mapping

    def partition(self, nodes: List[QNode], num_ranks: int) -> Dict[str, int]:
        result: Dict[str, int] = {}
        for node in nodes:
            if node.name in self._mapping:
                result[node.name] = self._mapping[node.name]
            else:
                result[node.name] = 0
        return result


class RoundRobinPartitioner(Partitioner):
    """
    Partition QNodes in a round-robin fashion across ranks.
    """

    def partition(self, nodes: List[QNode], num_ranks: int) -> Dict[str, int]:
        result: Dict[str, int] = {}
        for i, node in enumerate(nodes):
            result[node.name] = i % num_ranks
        return result


class StaticTopologyPartitioner(Partitioner):
    """
    Topology-aware static graph partitioner.

    Minimises the number of channels crossing between subnets 
    The algorithm runs in three phases:

    1. the highest-degree nodes are assigned
       first so they end up in partition interiors rather than on
       boundaries.
    2. the remaining nodes are iteratively
       assigned to the partition with which they share the most
       existing connections, respecting a configurable balance
       tolerance.
    3. boundary nodes are swapped between partition pairs whenever
       the swap reduces the totaledge cut, up to a fixed number of passes.

    Usage::

        partitioner = TopologyPartitioner(imbalance_tol=0.05, seed=42)
        mapping = partitioner.partition(nodes, num_ranks=4)
        mgr = SubnetManager(nodes, qchannels, cchannels, mapping, rank, sim)
    """

    def __init__(self, imbalance_tol: float = 0.05, seed: int = 42):
        if imbalance_tol < 0:
            raise ValueError("imbalance_tol must be non-negative")
        self.imbalance_tol = imbalance_tol
        self.seed = seed

    def partition(self, nodes: List[QNode], num_ranks: int) -> Dict[str, int]:
        n = len(nodes)
        if num_ranks <= 1 or n == 0:
            return {node.name: 0 for node in nodes}

        adj, degree = self.build_adjacency(nodes)

        max_nodes_per_rank = int(n / num_ranks * (1.0 + self.imbalance_tol)) + 1
        min_nodes_per_rank = max(1, int(n / num_ranks * (1.0 - self.imbalance_tol)))

        rng = random.Random(self.seed)

        assigned, partitions = self.seed_partitions(
            nodes, degree, num_ranks
        )

        self.greedy_grow(
            nodes, adj, assigned, partitions,
            num_ranks, max_nodes_per_rank, rng
        )

        if num_ranks >= 2:
            self.kl_refine_loop(
                adj, assigned, partitions,
                num_ranks, rng
            )

        return assigned

    @staticmethod
    def build_adjacency(nodes):
        """Return (adj, degree) dictionaries.

        ``adj[name]`` is a ``{neighbor_name: weight}`` dict where weight
        is the number of quantum + classic channels between the pair.
        """
        name_set = {node.name for node in nodes}  
        adj = defaultdict(lambda: defaultdict(int))
        degree: Dict[str, int] = defaultdict(int)

        for node in nodes:
            for ch in node.qchannels:
                for other in ch.node_list:
                    if other.name != node.name and other.name in name_set:
                        adj[node.name][other.name] += 1
                        degree[node.name] += 1
            for ch in node.cchannels:
                for other in ch.node_list:
                    if other.name != node.name and other.name in name_set:
                        adj[node.name][other.name] += 1
                        degree[node.name] += 1

        return adj, degree

    @staticmethod
    def seed_partitions(nodes, degree, num_ranks):
        """Pick the *num_ranks* highest-degree nodes as initial seeds."""
        assigned: Dict[str, int] = {}
        partitions = defaultdict(set)

        sorted_by_deg = sorted(nodes, key=lambda nd: degree[nd.name],
                               reverse=True)
        for rank_id in range(min(num_ranks, len(sorted_by_deg))):
            name = sorted_by_deg[rank_id].name
            assigned[name] = rank_id
            partitions[rank_id].add(name)

        return assigned, partitions

    def greedy_grow(self, nodes, adj,assigned, partitions,
                     num_ranks, max_nodes, rng):
        """Iteratively assign unassigned nodes to the partition that
        maximises internal connections."""
        unassigned = {n.name for n in nodes} - set(assigned)

        while unassigned:
            frontier = self.compute_frontier(
                unassigned, adj, assigned, partitions, max_nodes
            )

            if not frontier:
                self.fill_remainder(unassigned, assigned, partitions,
                                     num_ranks)
                break

            best_node, best_rank = self.pick_best(frontier, partitions, rng)

            if best_node is None:
                self.fill_remainder(unassigned, assigned, partitions,
                                     num_ranks)
                break

            assigned[best_node] = best_rank
            partitions[best_rank].add(best_node)
            unassigned.discard(best_node)

    @staticmethod
    def compute_frontier(unassigned, adj, assigned, partitions, max_nodes):
        """Return {node_name: [(rank, internal_connection_count), ...]}."""
        frontier: Dict[str, list] = {}
        for u_name in unassigned:
            connections: Dict[int, int] = defaultdict(int)
            for v_name, w in adj[u_name].items():
                if v_name in assigned:
                    connections[assigned[v_name]] += w
            candidates = [(r, cnt) for r, cnt in connections.items()
                          if len(partitions[r]) < max_nodes]
            if candidates:
                frontier[u_name] = candidates
        return frontier

    @staticmethod
    def pick_best(frontier, partitions, rng):
        """Pick the (node, rank) pair with the most internal
        connections; tie-break by partition emptiness."""
        best_node = None
        best_rank = -1
        best_gain = -1
        best_fullness = 1 << 30

        shuffled = list(frontier.items())
        rng.shuffle(shuffled)

        for u_name, candidates in shuffled:
            if not candidates:
                continue
            r, gain = max(candidates, key=lambda x: x[1])
            fullness = len(partitions[r])
            if (gain > best_gain or
                (gain == best_gain and fullness < best_fullness)):
                best_gain = gain
                best_rank = r
                best_node = u_name
                best_fullness = fullness

        return best_node, best_rank

    @staticmethod
    def fill_remainder(unassigned, assigned, partitions, num_ranks):
        """Assign any leftover orphans to the emptiest partition."""
        for u_name in list(unassigned):
            best_r = min(range(num_ranks),
                         key=lambda r: len(partitions[r]))
            assigned[u_name] = best_r
            partitions[best_r].add(u_name)
            unassigned.discard(u_name)


    def kl_refine_loop(self, adj, assigned, partitions,
                        num_ranks, rng):
        """Run multiple KL passes over all partition pairs."""
        for _ in range(3):
            improved = False
            rank_list = list(range(num_ranks))
            rng.shuffle(rank_list)

            for i_idx in range(len(rank_list)):
                for j_idx in range(i_idx + 1, len(rank_list)):
                    a, b = rank_list[i_idx], rank_list[j_idx]
                    if self.kl_pair(partitions[a], partitions[b], adj,
                                     assigned, a, b, rng):
                        improved = True

            if not improved:
                break

    @staticmethod
    def kl_pair(set_a, set_b, adj, assigned, rank_a, rank_b, rng):
        """Attempt one round of boundary swaps between partitions A and B."""
        boundary_a = {n for n in set_a
                      if any(assigned.get(nb) == rank_b for nb in adj[n])}
        boundary_b = {n for n in set_b
                      if any(assigned.get(na) == rank_a for na in adj[n])}

        if not boundary_a or not boundary_b:
            return False

        list_a = list(boundary_a)
        list_b = list(boundary_b)
        rng.shuffle(list_a)
        rng.shuffle(list_b)

        best_gain = 0
        best_pair = None

        for na in list_a[:30]:
            gain_a = compute_gain(na, rank_a, rank_b, adj, assigned)
            for nb in list_b[:30]:
                gain_b = compute_gain(nb, rank_b, rank_a, adj, assigned)
                total = gain_a + gain_b
                if nb in adj.get(na, {}):
                    total -= adj[na][nb] * 2
                if total > best_gain:
                    best_gain = total
                    best_pair = (na, nb)

        if best_pair is not None and best_gain > 0:
            na, nb = best_pair
            set_a.remove(na)
            set_a.add(nb)
            set_b.remove(nb)
            set_b.add(na)
            assigned[na] = rank_b
            assigned[nb] = rank_a
            return True

        return False


def compute_gain(node_name, from_rank, to_rank, adj, assigned):
    """Compute edge-cut reduction if *node_name* moves from *from_rank*
    to *to_rank* (external_edges - internal_edges)."""
    internal = 0
    external = 0
    for neighbor, w in adj.get(node_name, {}).items():
        r = assigned.get(neighbor)
        if r is None:
            continue
        if r == from_rank:
            internal += w
        elif r == to_rank:
            external += w
    return external - internal


class FlowAwarePartitioner(Partitioner):
    """
    Flow- and operation-aware static graph partitioner.

    Instead of minimising the edge cut, this partitioner minimises the number
    of *cross-process flows*: a flow is charged once when the nodes on its
    routed path do not all belong to the same process.  The search is a
    simulated-annealing walk over swaps of two nodes that live in different
    processes, so every candidate partition keeps the number of nodes per
    process equal to the balanced initial assignment.

    With ``op_balance > 0`` an additional term balances the per-rank operation
    load.  Every flow hop is executed by the rank that owns the node performing
    the swap, so the load of rank ``r`` is ``W_r = sum(w(v) for v in r)``, with
    ``w(v)`` the number of flows crossing node ``v``.  The energy is::

        E = (#cross-process flows)
            + op_balance * sum_r (W_r - mean(W))^2 / (R * mean(W)^2)

    The second term is normalised so that ``op_balance`` is independent of the
    number of flows.  Balancing ``W_r`` matters because the Global QSM barrier
    makes every rank wait for the slowest one: a partition that co-locates many
    flows (low cross-flow count) can otherwise leave one rank with most of the
    QSM operations.

    Parameters
    ----------
    flows : list of list of str
        One routed path per flow, from source to destination.
    op_balance : float
        Weight of the operation-load balance term (default 0.0 keeps the pure
        flow-aware objective).
    flow_weights : list of float, optional
        Per-flow weight used by ``w(v)`` (default: 1.0 per flow).  Must match
        the number of flows.
    iterations : int
        Number of annealing swaps (default 20000).
    t_start, t_end : float
        Start and end temperature of the geometric cooling schedule.
    seed : int
        Random seed of the annealing moves; the result is deterministic.

    Usage::

        partitioner = FlowAwarePartitioner(flow_paths, seed=42,
                                           op_balance=200.0)
        mapping = partitioner.partition(nodes, num_ranks=4)
    """

    def __init__(self, flows: List[List[str]], iterations: int = 20000,
                 t_start: float = 5.0, t_end: float = 0.01,
                 seed: int = 42, op_balance: float = 0.0,
                 flow_weights=None) -> None:
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        if t_start <= 0 or t_end <= 0:
            raise ValueError("temperatures must be positive")
        if op_balance < 0:
            raise ValueError("op_balance must be non-negative")
        self.flows = [list(path) for path in flows if len(path) > 1]
        self.iterations = iterations
        self.t_start = t_start
        self.t_end = t_end
        self.seed = seed
        self.op_balance = op_balance
        self.flow_weights = list(flow_weights) if flow_weights else None
        if self.flow_weights is not None and \
                len(self.flow_weights) != len(self.flows):
            raise ValueError("flow_weights must match the number of flows")

    @staticmethod
    def is_cross(path: List[str], assigned: Dict[str, int]) -> bool:
        """A flow is cross-process when its path visits more than one rank."""
        first = assigned.get(path[0])
        for name in path[1:]:
            if assigned.get(name) != first:
                return True
        return False

    def partition(self, nodes: List[QNode], num_ranks: int) -> Dict[str, int]:
        n = len(nodes)
        if num_ranks <= 1 or n == 0:
            return {node.name: 0 for node in nodes}

        names = [node.name for node in nodes]
        assigned: Dict[str, int] = {
            name: index % num_ranks for index, name in enumerate(names)}
        if not self.flows:
            return assigned

        paths = [tuple(path) for path in self.flows]
        incident: Dict[str, List[int]] = defaultdict(list)
        for index, path in enumerate(paths):
            for name in dict.fromkeys(path):
                if name in assigned:
                    incident[name].append(index)
        cross = [self.is_cross(path, assigned) for path in paths]
        energy = sum(cross)

        weights = [1.0] * len(paths)
        if self.flow_weights is not None:
            weights = list(self.flow_weights)
        node_weight: Dict[str, float] = defaultdict(float)
        for index, path in enumerate(paths):
            for name in dict.fromkeys(path):
                if name in assigned:
                    node_weight[name] += weights[index]

        by_rank: List[List[str]] = [[] for _ in range(num_ranks)]
        for name in names:
            by_rank[assigned[name]].append(name)

        rank_weight = [0.0] * num_ranks
        for name in names:
            rank_weight[assigned[name]] += node_weight.get(name, 0.0)
        total_weight = sum(rank_weight)
        mean_weight = total_weight / num_ranks if num_ranks else 0.0
        if self.op_balance > 0.0 and mean_weight > 0.0:
            energy += self.op_balance * sum(
                (value - mean_weight) ** 2 for value in rank_weight) \
                / (num_ranks * mean_weight * mean_weight)

        rng = random.Random(self.seed)
        best_energy = energy
        best = dict(assigned)

        for step in range(self.iterations):
            if self.iterations > 1:
                ratio = step / (self.iterations - 1)
                temperature = self.t_start * (self.t_end / self.t_start) ** ratio
            else:
                temperature = self.t_end

            rank_a = rng.randrange(num_ranks)
            rank_b = rng.randrange(num_ranks - 1)
            if rank_b >= rank_a:
                rank_b += 1
            if not by_rank[rank_a] or not by_rank[rank_b]:
                continue
            node_a = by_rank[rank_a][rng.randrange(len(by_rank[rank_a]))]
            node_b = by_rank[rank_b][rng.randrange(len(by_rank[rank_b]))]

            assigned[node_a], assigned[node_b] = rank_b, rank_a
            affected = set(incident.get(node_a, ()))
            affected.update(incident.get(node_b, ()))
            updated: Dict[int, bool] = {}
            delta = 0
            for index in affected:
                value = self.is_cross(paths[index], assigned)
                updated[index] = value
                if value != cross[index]:
                    delta += 1 if value else -1

            traded_a = node_weight.get(node_a, 0.0)
            traded_b = node_weight.get(node_b, 0.0)
            new_a = rank_weight[rank_a] - traded_a + traded_b
            new_b = rank_weight[rank_b] - traded_b + traded_a
            delta_energy = float(delta)
            if self.op_balance > 0.0 and mean_weight > 0.0:
                delta_energy += self.op_balance * (
                    (new_a - mean_weight) ** 2 + (new_b - mean_weight) ** 2
                    - (rank_weight[rank_a] - mean_weight) ** 2
                    - (rank_weight[rank_b] - mean_weight) ** 2) \
                    / (num_ranks * mean_weight * mean_weight)

            accept = delta_energy <= 0
            if not accept:
                accept = rng.random() < math.exp(
                    -delta_energy / max(temperature, 1e-12))
            if accept:
                for index, value in updated.items():
                    cross[index] = value
                energy += delta_energy
                rank_weight[rank_a] = new_a
                rank_weight[rank_b] = new_b
                by_rank[rank_a].remove(node_a)
                by_rank[rank_a].append(node_b)
                by_rank[rank_b].remove(node_b)
                by_rank[rank_b].append(node_a)
                if energy < best_energy:
                    best_energy = energy
                    best = dict(assigned)
            else:
                assigned[node_a], assigned[node_b] = rank_a, rank_b

        return best