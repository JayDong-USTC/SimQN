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

"""
Builds an 8-node line topology, generates adjacent-segment Werner-state
entanglements (AdjacentLinkEntanglementApp), and lets ConcurrentSwappingApp
swap them concurrently in hierarchical rounds.  The script prints every swap's
(ED_l, ED_r) record, the fidelity change, and whether the end-to-end pair was
established.

Run:
    python examples/concurrent_swapping_demo.py
"""

from qns.network.route.dijkstra import DijkstraRouteAlgorithm
from qns.network.topology.topo import ClassicTopology
from qns.simulator.simulator import Simulator
from qns.network import QuantumNetwork
from qns.network.topology import LineTopology
from qns.network.protocol import ConcurrentSwappingApp, AdjacentLinkEntanglementApp
import qns.utils.log as log


class VerboseConcurrentSwappingApp(ConcurrentSwappingApp):
    """ConcurrentSwappingApp that prints the whole per-level swap process."""

    def record_swap(self, fid_l, fid_r, fid_new, left_endpoint, right_endpoint):
        new_ed = self.ed_l + self.ed_r
        new_fid = "via QSM" if fid_new is None else f"{fid_new:.4f}"
        print(f"[SWAP] t={self._simulator.current_time} level={self.level} "
              f"node={self.own.name}: "
              f"{left_endpoint.name}:R (ED={self.ed_l}, F={fid_l:.4f}) + "
              f"{right_endpoint.name}:L (ED={self.ed_r}, F={fid_r:.4f}) "
              f"=> ED={new_ed}, F={new_fid} "
              f"(written to {left_endpoint.name}:R and {right_endpoint.name}:L)")
        super().record_swap(fid_l, fid_r, fid_new, left_endpoint, right_endpoint)


def main():
    num_nodes = 8
    src = "n1"
    dest = f"n{num_nodes}"
    init_fidelity = 0.99
    round_duration = 1.0
    gen_time = 0.0
    sim_end = 10.0

    topo = LineTopology(
        nodes_number=num_nodes,
        nodes_apps=[],
        qchannel_args={"delay": 0, "drop_rate": 0.0},
        cchannel_args={"delay": 0},
        memory_args=[{"capacity": 0, "decoherence_rate": 0.0}],
    )

    net = QuantumNetwork(
        topo=topo,
        classic_topo=ClassicTopology.Follow,
        route=DijkstraRouteAlgorithm(),
    )
    net.build_route()

    for node in net.nodes:
        gen_app = AdjacentLinkEntanglementApp(
            src=src, dest=dest, init_fidelity=init_fidelity, gen_time=gen_time)
        swap_app = VerboseConcurrentSwappingApp(
            src=src, dest=dest, init_fidelity=init_fidelity,
            round_duration=round_duration, gen_time=gen_time)
        node.add_apps(gen_app)
        node.add_apps(swap_app)

    net.add_request(src=net.get_node(src), dest=net.get_node(dest), attr={})

    sim = Simulator(0, sim_end, accuracy=10_000_000)
    log.install(sim)
    net.install(sim)
    path = net.query_route(net.get_node(src), net.get_node(dest))[0][2]
    print("[DIST] distributing adjacent EPRs: "
          + ", ".join(f"{a.name}:R <-> {b.name}:L"
                      for a, b in zip(path, path[1:])))
    sim.run()

    print("\n===== Summary =====")
    total_swaps = 0
    end_to_end_ok = False
    for node in net.nodes:
        for app in node.get_apps(ConcurrentSwappingApp):
            total_swaps += len(app.records)
            if app.success:
                end_to_end_ok = True
    print(f"total swaps performed: {total_swaps}")
    print(f"end-to-end entanglement established: {end_to_end_ok}")


if __name__ == "__main__":
    main()