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
Global Quantum State Manager.

This is the centralized, authoritative quantum state store described in
*Parallel Simulation of Quantum Networks with Distributed Quantum State
Management*.  It runs as a standalone process (started before the MPI workers)
and communicates with every worker's Local QSM over a length-prefixed JSON TCP
protocol.

The Global QSM:

* holds the authoritative copy of every cross-process shared state (keyed by
  the entanglement name);
* executes operations (``swap`` / ``distillation``) uploaded by the workers at
  the synchronization barrier;
* acts as a *barrier* for the QSM phase: a synchronization round is finalized
  only after every registered worker has uploaded its operations for that
  round, which guarantees that a worker never observes a shared state before
  the peer operation that produced it has been applied;
* routes the resulting ``set_epr`` / ``set_memory`` instructions back to the
  workers that own the affected endpoints.

The server is multi-threaded: one thread per worker connection.  A single lock
serializes access to the authoritative state store and to the barrier state.
(For the abstract fidelity models used by SimQN the operations are cheap and
have no inter-state dependencies, so a global lock is equivalent to per-qubit
locking here and keeps the implementation simple and correct.)
"""

import json
import logging
import socket
import struct
import threading
from typing import Any, Dict, List, Optional, Set

from qns.simulator.qsm_common import (
    QSM_OP_SWAP,
    QSM_OP_DISTILLATION,
    dict_to_state,
    state_to_dict,
)


logger = logging.getLogger(__name__)


QSM_DEFAULT_HOST = "127.0.0.1"
QSM_DEFAULT_PORT = 9527
HEADER = struct.Struct(">I")


class GlobalQSMState:
    """Authoritative state store and barrier coordinator."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.states: Dict[str, dict] = {}

        self.registered_ranks: Set[int] = set()
        self.num_ranks: Optional[int] = None
        self._stopped = False
        self.round_ops: Dict[int, Dict[int, List[dict]]] = {}
        self.round_synced: Dict[int, Set[int]] = {}
        self.round_responses: Dict[int, Dict[int, List[dict]]] = {}

    @property
    def stopped(self) -> bool:
        with self.lock:
            return self._stopped
    
    def dispatch(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        msg_type = msg.get("type")
        if msg_type == "register":
            return self.register(msg.get("rank"), msg.get("size"))
        if msg_type == "sync":
            return self.sync(msg.get("rank"), msg.get("round"), msg.get("ops") or [])
        if msg_type == "shutdown":
            return self.shutdown(msg.get("rank"))
        return {"status": "error", "message": f"unknown message type: {msg_type}"}

    def register(self, rank: int, size: Optional[int] = None) -> Dict[str, Any]:
        with self.cond:
            self.registered_ranks.add(rank)
            if size is not None:
                if self.num_ranks is None:
                    self.num_ranks = size
                    logger.info("QSM: expecting %d workers", size)
                elif self.num_ranks != size:
                    logger.warning(
                        "QSM: conflicting worker count %d (already %d)",
                        size, self.num_ranks)
            self.cond.notify_all()
        return {"status": "ok"}

    def sync(self, rank: int, round_no: int, ops: List[dict]) -> Dict[str, Any]:
        with self.cond:
            self.round_ops.setdefault(round_no, {})[rank] = ops
            self.round_synced.setdefault(round_no, set()).add(rank)
            self.maybe_finalize(round_no)

            responses = self.round_responses.get(round_no)
            while responses is None or rank not in responses:
                self.cond.wait()
                responses = self.round_responses.get(round_no)

            instructions = responses.pop(rank)
            if not responses:
                del self.round_responses[round_no]
                self.round_ops.pop(round_no, None)
                self.round_synced.pop(round_no, None)
            return {"status": "ok", "instructions": instructions}

    def shutdown(self, rank: Optional[int] = None) -> Dict[str, Any]:
        with self.cond:
            if rank is None:
                logger.info("QSM: shutdown requested by an external listener")
            else:
                logger.info("QSM: shutdown requested by rank %d", rank)
            self._stopped = True
            self.cond.notify_all()
        return {"status": "ok"}

    def maybe_finalize(self, round_no: int) -> None:
        if self.num_ranks is None:
            return
        if len(self.round_synced.get(round_no, ())) < self.num_ranks:
            return
        self.finalize_round(round_no)

    def finalize_round(self, round_no: int) -> None:
        ops_by_rank = self.round_ops.get(round_no, {})
        pending = []
        for rank in sorted(ops_by_rank):
            for seq, op in enumerate(ops_by_rank[rank]):
                pending.append((op.get("timestamp", 0), rank, seq, op))
        pending.sort(key=lambda item: (item[0], item[1], item[2]))

        instructions: Dict[int, List[dict]] = {}
        for _, _, _, op in pending:
            for instruction in self.execute_op(op):
                target_rank = instruction.pop("rank", None)
                if target_rank is not None:
                    instructions.setdefault(target_rank, []).append(instruction)
        for rank in self.round_synced.get(round_no, ()):
            instructions.setdefault(rank, [])

        self.round_responses[round_no] = instructions
        self.cond.notify_all()

    def execute_op(self, op: Dict[str, Any]) -> List[dict]:
        """Execute a single operation on the authoritative state and return
        the ``set_epr`` / ``set_memory`` instructions for *all* affected ranks
        (including the one that uploaded the operation).

        The Global QSM is the sole executor: the workers never compute the
        operation themselves, so the result must be pushed back to every
        endpoint.  The operation inputs are carried inside the op as full
        serialized snapshots, and stochastic operations additionally carry the
        ``prob_sample`` drawn on the uploading worker, which keeps serial and
        parallel results identical.
        """
        op_type = op.get("op")
        result_key = op.get("result_key")

        first = dict_to_state(op["first_state"])
        second = dict_to_state(op["second_state"])

        if op_type == QSM_OP_SWAP:
            result = first.swapping(
                second, name=result_key, prob_sample=op.get("prob_sample"))
        elif op_type == QSM_OP_DISTILLATION:
            result = first.distillation(
                second, name=result_key, prob_sample=op.get("prob_sample"))
        else:
            raise ValueError(f"unknown QSM operation: {op_type}")

        result.transmit_id = op.get("transmit_id")
        self.states[result_key] = state_to_dict(result)

        instructions: List[dict] = []
        state = state_to_dict(result)
        for endpoint in op.get("endpoints", []):
            target_rank = endpoint.get("rank")
            if target_rank is None:
                continue
            if endpoint.get("kind") == "memory":
                instructions.append({
                    "rank": target_rank,
                    "type": "set_memory",
                    "transmit_id": op.get("transmit_id"),
                    "node": endpoint.get("node"),
                    "side": endpoint.get("side"),
                    "far": endpoint.get("far"),
                    "ed": endpoint.get("ed"),
                    "state": state,
                })
                continue
            instructions.append({
                "rank": target_rank,
                "type": "set_epr",
                "transmit_id": op.get("transmit_id"),
                "node": endpoint.get("node"),
                "role": endpoint.get("role"),
                "state": state,
            })
        return instructions


def recv_exact(conn: socket.socket, size: int) -> Optional[bytes]:
    buf = b""
    while len(buf) < size:
        chunk = conn.recv(size - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def send_response(conn: socket.socket, response: Dict[str, Any]) -> None:
    payload = json.dumps(response, ensure_ascii=False).encode("utf-8")
    conn.sendall(HEADER.pack(len(payload)) + payload)


def handle_connection(conn: socket.socket, state: GlobalQSMState) -> None:
    peername = conn.getpeername()
    logger.debug("QSM: connection from %s", peername)
    try:
        while not state.stopped:
            header = recv_exact(conn, HEADER.size)
            if header is None:
                break
            (length,) = HEADER.unpack(header)
            body = recv_exact(conn, length)
            if body is None:
                break
            msg = json.loads(body.decode("utf-8"))
            response = state.dispatch(msg)
            send_response(conn, response)
            if msg.get("type") == "shutdown":
                break
    except (ConnectionError, OSError, json.JSONDecodeError, ValueError) as e:
        logger.debug("QSM: connection %s closed with error: %s", peername, e)
    finally:
        try:
            conn.close()
        except OSError:
            pass
        logger.debug("QSM: connection from %s closed", peername)


def run_qsm_server(host: str = QSM_DEFAULT_HOST,
                   port: int = QSM_DEFAULT_PORT) -> None:
    """Entry point for the standalone Global QSM process."""
    logging.basicConfig(level=logging.DEBUG,
                        format="[QSM] %(asctime)s %(message)s")

    state = GlobalQSMState()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(64)
    server.settimeout(1.0)
    logger.info("QSM server listening on %s:%d", host, port)

    threads: List[threading.Thread] = []
    try:
        while not state.stopped:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=handle_connection, args=(conn, state), daemon=True)
            t.start()
            threads.append(t)
    finally:
        server.close()

    for t in threads:
        t.join(timeout=2.0)

    logger.info("QSM server stopped")


if __name__ == "__main__":
    run_qsm_server()