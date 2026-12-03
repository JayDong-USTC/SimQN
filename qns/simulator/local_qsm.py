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
Local Quantum State Manager (thin submitter).

In the MPI simulator every worker process owns one :class:`LocalQSM`.
Following the design of *Parallel Simulation of Quantum Networks with
Distributed Quantum State Management*, the Global QSM is the *only* executor of
cross-process entanglement operations, and the authoritative copy of every
shared state lives in the Global QSM.

SimQN represents quantum states with lightweight fidelity-based models
(``Werner``/``Bell``/``Mixed``) rather than density matrices, so -- unlike
SeQUeNCe -- there is no expensive local matrix computation to offload.  The
Local QSM therefore holds no quantum state of its own; it only keeps the
pending-operation queue and acts as a pure "order placer".  When a worker
encounters a cross-process ``swap`` / ``distillation`` it only serializes the
operation (inputs + timestamp + an explicit random sample) and queues it.  The
queue is flushed to the Global QSM at the synchronization barrier; the Global
QSM executes every operation in timestamp order and returns ``set_epr`` /
``set_memory`` instructions that the worker then applies: ``set_epr`` updates
the ``EntanglementDistributionApp`` transmit state of an affected endpoint,
while ``set_memory`` writes a shared memory slot (e.g. ``node:L``/``node:R``).

A worker never computes a cross-process operation locally and never writes an
endpoint itself -- this makes the Global QSM the single source of truth and
removes cross-process quantum-state inconsistency by construction.
"""

from typing import Any, Dict, List, Optional

from qns.models.epr.entanglement import BaseEntanglement
from qns.simulator.qsm_common import (
    QSM_OP_SWAP,
    QSM_OP_DISTILLATION,
    state_to_dict,
)
from qns.utils.rnd import get_rand


class LocalQSM:
    """Process-local submitter that forwards operations to the Global QSM."""

    def __init__(self, rank: int, client: Any, simulator: Any = None):
        self.rank = rank
        self.client = client
        self.sim = simulator
        self.pending_ops: List[dict] = []

    def now(self) -> int:
        """Return the current simulation time slot, used to timestamp ops."""
        sim = self.sim
        if sim is not None:
            t = getattr(sim, "local_time", None)
            if t is not None:
                return int(t.time_slot)
        return 0

    def run_swap(self,
                 first: BaseEntanglement,
                 second: BaseEntanglement,
                 result_name: str,
                 transmit_id: Optional[str] = None,
                 endpoints: Optional[List[Dict[str, Any]]] = None,
                 prob_sample: Optional[float] = None) -> None:
        """Queue an entanglement swap for authoritative execution by the Global QSM.

        The worker is a pure "order placer": it does *not* compute the swap
        and does *not* write any endpoint.  It only serializes the two input
        states, draws a single ``prob_sample`` (to keep the local RNG sequence
        aligned with the serial simulator) and queues the operation.  The
        Global QSM executes it in timestamp order and pushes the result back
        to every affected rank (including this one) as ``set_epr`` instructions
        (or ``set_memory`` when an endpoint is a shared memory slot).

        Args:
            first: the first entanglement (consumed).
            second: the second entanglement (consumed).
            result_name: name of the produced entanglement.
            transmit_id: the distribution request this operation belongs to.
            endpoints: list of endpoint descriptors.  An application endpoint
                is ``{"rank", "node", "role"}``; a shared memory slot is
                ``{"rank", "node", "kind": "memory", "side", "far", "ed"}``.
            prob_sample: an explicit random sample in [0, 1).  When None it is
                drawn once here and reused by the Global QSM.

        Returns:
            None -- the result only becomes available through the instructions
            returned by :meth:`flush`.
        """
        if prob_sample is None:
            prob_sample = get_rand()

        self.queue(
            op=QSM_OP_SWAP,
            first_state=state_to_dict(first),
            second_state=state_to_dict(second),
            result_name=result_name,
            transmit_id=transmit_id,
            endpoints=endpoints,
            prob_sample=prob_sample,
        )

    def run_distillation(self,
                         first: BaseEntanglement,
                         second: BaseEntanglement,
                         result_name: str,
                         transmit_id: Optional[str] = None,
                         endpoints: Optional[List[Dict[str, Any]]] = None,
                         prob_sample: Optional[float] = None) -> None:
        """Queue an entanglement distillation for authoritative execution by the
        Global QSM.

        Same contract as :meth:`run_swap`: no local computation, only
        serialization + queueing.  A single ``prob_sample`` is drawn here (or
        supplied by the caller) and reused by the Global QSM so serial and
        parallel results are identical.
        """
        if prob_sample is None:
            prob_sample = get_rand()

        self.queue(
            op=QSM_OP_DISTILLATION,
            first_state=state_to_dict(first),
            second_state=state_to_dict(second),
            result_name=result_name,
            transmit_id=transmit_id,
            endpoints=endpoints,
            prob_sample=prob_sample,
        )

    def queue(self, op: str, first_state: Dict[str, Any],
               second_state: Dict[str, Any], result_name: str,
               transmit_id: Optional[str],
               endpoints: Optional[List[Dict[str, Any]]],
               prob_sample: Optional[float]) -> None:
        """Append one serialized operation to the pending queue.

        The current simulation time is captured as the operation timestamp so
        that the Global QSM can order all workers' operations deterministically
        (timestamp, rank, enqueue order).

        Args:
            op: operation kind (``QSM_OP_SWAP`` or ``QSM_OP_DISTILLATION``).
            first_state: serialized state of the first input entanglement.
            second_state: serialized state of the second input entanglement.
            result_name: name of the produced entanglement.
            transmit_id: the distribution request this operation belongs to.
            endpoints: endpoint descriptors; see :meth:`run_swap`.
            prob_sample: random sample used by the stochastic operation.
        """
        self.pending_ops.append({
            "op": op,
            "timestamp": self.now(),
            "first_key": first_state.get("name"),
            "second_key": second_state.get("name"),
            "result_key": result_name,
            "first_state": first_state,
            "second_state": second_state,
            "transmit_id": transmit_id,
            "endpoints": endpoints or [],
            "prob_sample": prob_sample,
        })

    @property
    def haspending_ops(self) -> bool:
        """Whether any cross-process operation is queued for the next barrier."""
        return bool(self.pending_ops)

    def flush(self, round_no: int = 0) -> List[dict]:
        """Upload queued operations to the Global QSM and return this rank's
        pending instructions.

        Called once per synchronization barrier.  Returns a list of
        instruction dicts for this rank: ``set_epr`` updates the endpoint
        application state, ``set_memory`` writes a shared memory slot.

        Args:
            round_no: the synchronization round. Every worker must pass the
                same round number so the Global QSM can barrier on it.
        """
        ops = self.pending_ops
        self.pending_ops = []
        return self.client.sync(ops, round_no=round_no)

    def close(self) -> None:
        """Shut down the transport layer (if any)."""
        if self.client is not None:
            self.client.close()