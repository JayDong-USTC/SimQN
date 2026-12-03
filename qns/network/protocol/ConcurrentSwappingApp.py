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
Concurrent (nested / hierarchical) entanglement swapping on a linear path.

This module implements the "Concurrent Swapping" algorithm as two SimQN
applications:

1. :class:`AdjacentLinkEntanglementApp`
   Generates the elementary *adjacent-segment* Werner-state entanglements on
   every edge of the end-to-end path.  It plays the role of the resource
   provider (the part of ``EntanglementDistributionApp`` that produces raw
   link-level EPR pairs), and stores one local "half" at each endpoint with
   metadata ``far`` (the other endpoint node) and ``ED`` (entanglement degree,
   i.e. the number of elementary links spanned).

2. :class:`ConcurrentSwappingApp`
   Runs on every node of the path.  In its ``install`` method it obtains the
   path P and its own 1-based position ``i`` from the routing table, computes
   the algorithm's ``(ED_l, ED_r)`` pair, and schedules a swap check at the
   same *simulation time* as the other nodes of the same level.  Because every
   eligible node performs its BSM in the same time slot, the swaps are
   concurrent in the discrete-event sense: no node waits for a hop-by-hop
   serial pipeline.
"""

import hashlib
import json
import uuid
from typing import Any, Dict, List, Optional

from qns.entity.cchannel.cchannel import ClassicPacket, RecvClassicPacket
from qns.entity.memory.memory import QuantumMemory
from qns.entity.node.app import Application
from qns.entity.node.node import QNode
from qns.entity.qchannel.qchannel import RecvQubitPacket
from qns.models.epr import BellStateEntanglement, WernerStateEntanglement
from qns.network import QuantumNetwork
from qns.simulator.event import func_to_event
from qns.simulator.simulator import Simulator
from qns.utils.rnd import get_rand


def v2(n: int) -> int:
    """Return the 2-adic valuation of ``n`` (largest k with 2**k | n).

    This is the helper behind the ``j`` selection in the ED formula:
    ``i - 1 = 2**(j-1) * (2*k + 1)``.
    """
    if n <= 0:
        return 0
    k = 0
    while n % 2 == 0:
        n //= 2
        k += 1
    return k


class ConcurrentSwappingApp(Application):
    """Per-node application implementing the Concurrent Swapping algorithm.

    Each intermediate node N_i of the path P performs a BSM between its left
    entanglement (towards the source) and its right entanglement (towards the
    destination) as soon as their ED values equal the formula's
    ``(ED_l, ED_r)``.  The result is a longer entanglement whose ``ED`` is the
    sum of the two spans, written back to the two far-end nodes.
    """

    def __init__(self, src: str, dest: str, init_fidelity: float = 0.99,
                 round_duration: float = 1.0, gen_time: float = 0.0):
        """
        Args:
            src: name of the source (left-most) node of the end-to-end request.
            dest: name of the destination (right-most) node.
            init_fidelity: fidelity of the freshly generated elementary links.
            round_duration: simulation seconds between two swap levels.
            gen_time: the time at which adjacent links are generated; the first
                swap round is scheduled at ``gen_time + round_duration``.
        """
        super().__init__()
        self.src_name = src
        self.dest_name = dest
        self.init_fidelity = init_fidelity
        self.round_duration = round_duration
        self.gen_time = gen_time

        self.net: Optional[QuantumNetwork] = None
        self.own: Optional[QNode] = None
        self.memory: Optional[QuantumMemory] = None
        self.path: List[QNode] = []
        self.l: int = 0       
        self.i: Optional[int] = None   
        self.src: Optional[QNode] = None
        self.dest: Optional[QNode] = None
        self.ed_l: Optional[int] = None
        self.ed_r: Optional[int] = None
        self.level: int = 0

        self.records: List[dict] = []
        self.success = False
        self.done = False
        self.cross_swaps = 0
        self.cross_successes = 0
        self.qsm_ops = 0
        self.verbose = True

    def install(self, node: QNode, simulator: Simulator):
        if not self.init_path(node, simulator):
            return
        t = self._simulator.time(
            sec=self.gen_time + self.round_duration * self.level)
        event = func_to_event(t, self.check_and_swap, by=self, level=self.level)
        self._simulator.add_event(event)

    def init_path(self, node: QNode, simulator: Simulator) -> bool:
        """Fill the path context; return True for intermediate path nodes."""
        super().install(node, simulator)
        self.own = self._node
        self.memory = self.own.memories[0]
        self.net = self.own.network

        src_node = self.net.get_node(self.src_name)
        dest_node = self.net.get_node(self.dest_name)
        if src_node is None or dest_node is None:
            return False

        result = self.net.query_route(src_node, dest_node)
        if len(result) == 0:
            return False
        path: List[QNode] = result[0][2]
        self.path = path
        self.l = len(path)
        self.src = path[0]
        self.dest = path[-1]

        try:
            self.i = path.index(self.own) + 1
        except ValueError:
            self.i = None
            return False

        if self.i == 1 or self.i == self.l:
            return False

        self.ed_l, self.ed_r, self.level = self.compute_ed(self.i, self.l)
        return True

    def compute_ed(self, i: int, l: int):
        """Compute (ED_l, ED_r) and the level ``j`` for node position ``i``.

        ED_l = min(2**(j-1), 2**(j-1) + k*2**j + 1)
                with 2**(j-1) + k*2**j + 1 == i
        ED_r = min(ED_l, l - i)
        """
        m = i - 1
        if m <= 0:
            return 1, 1, 1
        jm1 = v2(m)               
        j = jm1 + 1
        ed_l = 2 ** jm1
        ed_r = min(ed_l, l - i)
        return ed_l, ed_r, j

    @staticmethod
    def key(node: QNode, side: str) -> str:
        """Deterministic memory key for a node's qubit on the given side."""
        return f"{node.name}:{side}"

    def write_to_node(self, node: QNode, side: str, epr) -> None:
        """Store ``epr`` as the ``side`` half at ``node`` (replace if present).

        The qubit is renamed to the deterministic ``node:side`` key so that the
        memory can be looked up by side string later.
        """
        if not self.owns(node):
            return
        mem: QuantumMemory = node.memories[0]
        key = self.key(node, side)
        old = mem.get(key)
        if old is not None:
            mem.read(key)
        epr.name = key
        if not mem.write(epr):
            raise RuntimeError(f"memory full at {node.name}")

    def check_and_swap(self, level: Optional[int] = None):
        """The nested traversal over L and R.

        Finds the (unique) left qubit with ``ED == ED_l`` and the right qubit
        with ``ED == ED_r``, then performs the BSM via
        ``WernerStateEntanglement.swapping``.
        """
        if self.i is None or self.ed_l is None or self.ed_r is None:
            return
        if self.done:
            return

        left_epr = self.memory.get(self.key(self.own, "L"))
        right_epr = self.memory.get(self.key(self.own, "R"))
        if left_epr is None or right_epr is None:
            return

        if getattr(left_epr, "ED", None) != self.ed_l:
            return
        if getattr(right_epr, "ED", None) != self.ed_r:
            return

        lq = self.memory.read(self.key(self.own, "L"))
        rq = self.memory.read(self.key(self.own, "R"))
        if lq is None or rq is None:
            return
        
        fid_before_l = lq.fidelity
        fid_before_r = rq.fidelity

        new_ed = self.ed_l + self.ed_r
        left_endpoint = lq.far
        right_endpoint = rq.far

        if self.is_cross_process(left_endpoint, right_endpoint):
            self.queue_qsm_swap(lq, rq, left_endpoint, right_endpoint, new_ed)
            self.cross_successes += 1
            self.record_swap(fid_before_l, fid_before_r, None,
                             left_endpoint, right_endpoint)
            return

        fid_new = lq.swapping(rq, name=uuid.uuid4().hex).fidelity

        left_half = WernerStateEntanglement(fidelity=fid_new, name=uuid.uuid4().hex)
        left_half.far = right_endpoint
        left_half.ED = new_ed
        right_half = WernerStateEntanglement(fidelity=fid_new, name=uuid.uuid4().hex)
        right_half.far = left_endpoint
        right_half.ED = new_ed

        self.write_to_node(left_endpoint, "R", left_half)
        self.write_to_node(right_endpoint, "L", right_half)

        self.record_swap(fid_before_l, fid_before_r, fid_new,
                         left_endpoint, right_endpoint)

    def node_rank(self, node: QNode) -> Optional[int]:
        get_rank = getattr(self._simulator, "get_node_rank", None)
        if get_rank is None:
            return None
        return get_rank(node.name)

    def owns(self, node: QNode) -> bool:
        node_rank = self.node_rank(node)
        my_rank = getattr(self._simulator, "rank", None)
        if node_rank is None or my_rank is None:
            return True
        return node_rank == my_rank

    def is_cross_process(self, left_endpoint: QNode,
                         right_endpoint: QNode) -> bool:
        sim = self._simulator
        if not getattr(sim, "qsm_enabled", False):
            return False
        if getattr(sim, "qsm", None) is None:
            return False
        return not (self.owns(left_endpoint) and self.owns(right_endpoint))

    def queue_qsm_swap(self, lq, rq, left_endpoint: QNode,
                       right_endpoint: QNode, new_ed: int) -> None:
        endpoints = [
            {"rank": self.node_rank(left_endpoint), "node": left_endpoint.name,
             "kind": "memory", "side": "R", "far": right_endpoint.name,
             "ed": new_ed},
            {"rank": self.node_rank(right_endpoint), "node": right_endpoint.name,
             "kind": "memory", "side": "L", "far": left_endpoint.name,
             "ed": new_ed},
        ]
        self.cross_swaps += 1
        self.qsm_ops += 1
        self._simulator.qsm.run_swap(
            first=lq, second=rq, result_name=uuid.uuid4().hex,
            transmit_id=None, endpoints=endpoints)

    def record_swap(self, fid_l: float, fid_r: float, fid_new,
                    left_endpoint: QNode, right_endpoint: QNode) -> None:
        self.records.append({
            "node": self.own.name,
            "level": self.level,
            "ed_l": self.ed_l,
            "ed_r": self.ed_r,
            "fid_l": fid_l,
            "fid_r": fid_r,
            "fid_new": fid_new,
            "left_endpoint": left_endpoint.name,
            "right_endpoint": right_endpoint.name,
        })
        self.done = True
        if left_endpoint.name == self.src_name and right_endpoint.name == self.dest_name:
            self.success = True
            if self.verbose and fid_new is None:
                print(f"[SUCCESS] end-to-end entanglement established "
                      f"{self.src_name} <-> {self.dest_name} via Global QSM")
            elif self.verbose:
                print(f"[SUCCESS] end-to-end entanglement established "
                      f"{self.src_name} <-> {self.dest_name} "
                      f"fidelity={fid_new:.4f}")


class AdjacentLinkEntanglementApp(Application):
    """Generate one elementary Werner entanglement per edge of the path.

    This is the resource-generation half of ``EntanglementDistributionApp``:
    for a linear path ``[n1, n2, ..., nL]`` it creates the adjacent EPR pairs
    ``(n1,n2), (n2,n3), ...`` at ``gen_time`` and stores a local half at each
    endpoint with ``ED = 1`` (a single elementary link).
    """

    def __init__(self, src: str, dest: str, init_fidelity: float = 0.99,
                 gen_time: float = 0.0):
        super().__init__()
        self.src_name = src
        self.dest_name = dest
        self.init_fidelity = init_fidelity
        self.gen_time = gen_time
        self.path: List[QNode] = []

    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own = self._node
        src_node = self.own.network.get_node(self.src_name)
        dest_node = self.own.network.get_node(self.dest_name)
        if src_node is None or dest_node is None:
            return
        result = self.own.network.query_route(src_node, dest_node)
        if len(result) == 0:
            return
        self.path = result[0][2]
        if self.own != src_node:
            return

        t = self._simulator.time(sec=self.gen_time)
        event = func_to_event(t, self.generate, by=self)
        self._simulator.add_event(event)

    def generate(self):
        """Create the adjacent link entanglements on every path edge."""
        print(f"[GEN] generating adjacent entanglements on path "
              f"{[n.name for n in self.path]}")
        for idx in range(len(self.path) - 1):
            left_node = self.path[idx]
            right_node = self.path[idx + 1]

            epr = WernerStateEntanglement(fidelity=self.init_fidelity,
                                          name=uuid.uuid4().hex)
            epr.ED = 1
            epr.far = right_node
            self.write_to_node(left_node, "R", epr)

            epr2 = WernerStateEntanglement(fidelity=self.init_fidelity,
                                           name=uuid.uuid4().hex)
            epr2.ED = 1
            epr2.far = left_node
            self.write_to_node(right_node, "L", epr2)

    @staticmethod
    def key(node: QNode, side: str) -> str:
        return f"{node.name}:{side}"

    def write_to_node(self, node: QNode, side: str, epr) -> None:
        """Store ``epr`` as the ``side`` half at ``node`` (replace if present)."""
        mem: QuantumMemory = node.memories[0]
        key = self.key(node, side)
        old = mem.get(key)
        if old is not None:
            mem.read(key)
        epr.name = key
        if not mem.write(epr):
            raise RuntimeError(f"memory full at {node.name}")


class ChannelAdjacentLinkEntanglementApp(Application):
    """Generate each adjacent link through a real quantum channel.

    Each node ``n_i`` (except the last one) creates one EPR pair at
    ``gen_time``, keeps the local half in ``n_i:R`` and sends the other half
    through the quantum channel to ``n_{i+1}``.  The remote half is stored in
    ``n_{i+1}:L`` only when ``RecvQubitPacket`` arrives, so link delay, drop
    rate and transfer error are all exercised by the channel implementation.

    This is the channel-level counterpart of
    :class:`AdjacentLinkEntanglementApp` (which writes both halves directly
    into memory and is kept for the old idealised demo).
    """

    def __init__(self, src: str, dest: str, init_fidelity: float = 0.99,
                 gen_time: float = 0.0, epr_model: str = "werner",
                 swap_prob: float = 1.0, gen_prob: float = 1.0,
                 loss_prob: float = 0.0):
        super().__init__()
        self.src_name = src
        self.dest_name = dest
        self.init_fidelity = init_fidelity
        self.gen_time = gen_time
        self.epr_model = epr_model
        self.swap_prob = swap_prob
        self.gen_prob = gen_prob
        self.loss_prob = loss_prob
        self.path: List[QNode] = []
        self.i: Optional[int] = None
        self.add_handler(self.RecvQubitHandler, [RecvQubitPacket])
        self.add_handler(self.RecvClassicHandler, [RecvClassicPacket])

    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own = self._node
        net = self.own.network
        if net is None:
            return
        src_node = net.get_node(self.src_name)
        dest_node = net.get_node(self.dest_name)
        if src_node is None or dest_node is None:
            return
        result = net.query_route(src_node, dest_node)
        if len(result) == 0:
            return
        self.path = result[0][2]
        try:
            self.i = self.path.index(self.own) + 1
        except ValueError:
            self.path = []
            return

        t = simulator.time(sec=self.gen_time)
        self._simulator.add_event(func_to_event(t, self.generate, by=self))

    def generate(self):
        """Send this node's right-hand half over the quantum channel."""
        if not self.path or self.i is None or self.i >= len(self.path):
            return
        right_node = self.path[self.i]
        channel = self.own.get_qchannel(right_node)
        if channel is None:
            return
        if not self.link_ok(self.own, right_node):
            return
        if not self.link_not_lost(self.own, right_node):
            return

        local_half = self.make_epr()
        local_half.ED = 1
        local_half.far = right_node
        local_half.ready = False
        remote_half = self.make_epr()
        remote_half.ED = 1
        remote_half.far = None
        local_half.transfer_error_model(
            channel.length, channel.decoherence_rate,
            **channel.transfer_error_model_args)

        self.write_to_node(self.own, "R", local_half)
        channel.send(remote_half, right_node)

    def RecvQubitHandler(self, node: QNode, event: RecvQubitPacket):
        """Store the arriving half and herald the link to the sender.

        The receiver's half exists as soon as the photon is detected, so it is
        marked ``ready`` immediately; the sender's half becomes ready only when
        the classical acknowledgement arrives.
        """
        epr = event.qubit
        qchannel = event.qchannel
        if epr is None or qchannel is None or len(qchannel.node_list) < 2:
            return
        if qchannel.node_list[0] == self.own:
            from_node = qchannel.node_list[1]
        else:
            from_node = qchannel.node_list[0]
        epr.ED = 1
        epr.far = from_node
        epr.ready = True
        self.write_to_node(self.own, "L", epr)

        cchannel = self.own.get_cchannel(from_node)
        if cchannel is None:
            return
        ack = ClassicPacket(
            msg={"cmd": "link_ack",
                 "edge": [from_node.name, self.own.name]},
            src=self.own, dest=from_node)
        cchannel.send(ack, next_hop=from_node)

    def RecvClassicHandler(self, node: QNode, event: RecvClassicPacket):
        """Mark the sender's right half ready on ``link_ack``."""
        msg = event.packet.get()
        if msg.get("cmd") != "link_ack":
            return
        key = self.key(self.own, "R")
        epr = self.own.memories[0].get(key)
        if epr is not None:
            epr.ready = True

    def make_epr(self):
        if self.epr_model == "bell":
            epr = BellStateEntanglement(
                name=uuid.uuid4().hex, p_swap=self.swap_prob)
            epr.fidelity = 1.0
            return epr
        return WernerStateEntanglement(
            fidelity=self.init_fidelity, name=uuid.uuid4().hex)

    def link_ok(self, left: QNode, right: QNode) -> bool:
        if self.gen_prob >= 1.0:
            return True
        if self.gen_prob <= 0.0:
            return False
        first, second = sorted((left.name, right.name))
        key = f"gen|{self.src_name}|{self.dest_name}|{first}|{second}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        sample = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return sample < self.gen_prob

    def link_not_lost(self, left: QNode, right: QNode) -> bool:
        """Deterministic transmission-loss decision.

        The stock ``QuantumChannel`` draws its drop decision from the process
        RNG, whose order differs between serial and partitioned runs.  To keep
        the channel-level benchmark reproducible, loss is instead sampled here
        from the link identity; the qchannel drop_rate is kept at zero.
        """
        if self.loss_prob <= 0.0:
            return True
        if self.loss_prob >= 1.0:
            return False
        first, second = sorted((left.name, right.name))
        key = f"loss|{self.src_name}|{self.dest_name}|{first}|{second}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        sample = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return sample >= self.loss_prob

    @staticmethod
    def key(node: QNode, side: str) -> str:
        return f"{node.name}:{side}"

    def write_to_node(self, node: QNode, side: str, epr) -> None:
        mem: QuantumMemory = node.memories[0]
        key = self.key(node, side)
        old = mem.get(key)
        if old is not None:
            mem.read(key)
        epr.name = key
        if not mem.write(epr):
            raise RuntimeError(f"memory full at {node.name}")