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
Transport layer of the Local QSM.

Each MPI worker process owns one :class:`QSMClient` that talks to the Global
QSM over a length-prefixed JSON TCP protocol.  Communication is synchronous
(blocking) and happens only at the synchronization barrier, so no background
thread is required on the worker side.
"""

import json
import logging
import socket
import struct
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

QSM_DEFAULT_HOST = "127.0.0.1"
QSM_DEFAULT_PORT = 9527
QSM_CONNECT_RETRIES = 30
QSM_RETRY_DELAY = 0.5

_HEADER = struct.Struct(">I")


class QSMClient:
    """TCP transport for the Local QSM."""

    def __init__(self, host: str = QSM_DEFAULT_HOST,
                 port: int = QSM_DEFAULT_PORT,
                 rank: int = 0):
        self._host = host
        self._port = port
        self._rank = rank
        self._sock: Optional[socket.socket] = None

    def connect(self) -> None:
        """Connect to the Global QSM with retry logic."""
        for attempt in range(QSM_CONNECT_RETRIES):
            try:
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._sock.settimeout(120.0)
                self._sock.connect((self._host, self._port))
                logger.debug("QSM client (rank=%d): connected to %s:%d",
                             self._rank, self._host, self._port)
                break
            except (ConnectionRefusedError, OSError) as e:
                self._sock = None
                if attempt < QSM_CONNECT_RETRIES - 1:
                    logger.debug("QSM client (rank=%d): retry %d/%d (%s)",
                                 self._rank, attempt + 1, QSM_CONNECT_RETRIES, e)
                    time.sleep(QSM_RETRY_DELAY)
                else:
                    raise ConnectionError(
                        f"Failed to connect to QSM at {self._host}:{self._port} "
                        f"after {QSM_CONNECT_RETRIES} attempts") from e

    def close(self) -> None:
        """Close the connection to the Global QSM."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def register(self, size: Optional[int] = None) -> None:
        """Register this rank with the Global QSM.

        Args:
            size: total number of MPI workers. The Global QSM uses this to
                know when every worker has reached a synchronization round.
        """
        self.request({"type": "register", "rank": self._rank, "size": size})

    def sync(self, ops: List[dict], round_no: int = 0) -> List[dict]:
        """Upload ``ops`` to the Global QSM and return this rank's pending
        instructions.

        Args:
            ops: ordered list of operation dicts (``swap`` / ``distillation``).
            round_no: the synchronization round. Every worker must pass the
                same round number so the Global QSM can barrier on it.

        Returns:
            list of instruction dicts to apply to local node memory.
        """
        resp = self.request({
            "type": "sync",
            "rank": self._rank,
            "round": round_no,
            "ops": ops,
        })
        return resp.get("instructions", [])

    def shutdown(self) -> None:
        """Ask the Global QSM to shut down (rank 0 only in practice)."""
        self.request({"type": "shutdown"})

    def request(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        if self._sock is None:
            raise RuntimeError("QSM client is not connected")

        payload = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        self._sock.sendall(_HEADER.pack(len(payload)) + payload)

        header = self.recv_exact(_HEADER.size)
        (length,) = _HEADER.unpack(header)
        body = self.recv_exact(length)
        return json.loads(body.decode("utf-8"))

    def recv_exact(self, size: int) -> bytes:
        buf = b""
        while len(buf) < size:
            chunk = self._sock.recv(size - len(buf))
            if not chunk:
                raise ConnectionError("QSM server closed the connection")
            buf += chunk
        return buf