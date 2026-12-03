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
Shared serialization helpers for the Quantum State Manager (QSM).

SimQN represents network-level quantum states as fidelity-based abstract
entanglement models (``WernerStateEntanglement``, ``BellStateEntanglement``,
``MixedStateEntanglement``) rather than amplitude vectors / density matrices.
These helpers convert those model objects to/from JSON-serializable dicts so
that the Global QSM (a separate process) can hold the authoritative state and
execute operations on it.
"""

from typing import Any, Dict, Optional

from qns.models.epr.entanglement import BaseEntanglement
from qns.models.epr.werner import WernerStateEntanglement
from qns.models.epr.bell import BellStateEntanglement
from qns.models.epr.mixed import MixedStateEntanglement

QSM_DEFAULT_HOST = "127.0.0.1"
QSM_DEFAULT_PORT = 9527
QSM_OP_SWAP = "swap"
QSM_OP_DISTILLATION = "distillation"


def node_name(node: Any) -> Optional[str]:
    """Return the name of a QNode-like object, or the string itself."""
    if node is None:
        return None
    if isinstance(node, str):
        return node
    return getattr(node, "name", None)


def state_to_dict(epr: BaseEntanglement) -> Dict[str, Any]:
    """Serialize an entanglement model object into a JSON-safe dict."""
    d: Dict[str, Any] = {
        "class": epr.__class__.__name__,
        "name": getattr(epr, "name", None),
        "is_decoherenced": getattr(epr, "is_decoherenced", False),
        "src": node_name(getattr(epr, "src", None)),
        "dst": node_name(getattr(epr, "dst", None)),
        "transmit_id": getattr(epr, "transmit_id", None),
    }

    if isinstance(epr, WernerStateEntanglement):
        d["w"] = float(epr.w)
    elif isinstance(epr, BellStateEntanglement):
        d["fidelity"] = float(getattr(epr, "fidelity", 1.0))
        d["p_swap"] = float(getattr(epr, "p_swap", 1.0))
    elif isinstance(epr, MixedStateEntanglement):
        d["fidelity"] = float(epr.fidelity)
        d["b"] = float(epr.b)
        d["c"] = float(epr.c)
        d["d"] = float(epr.d)

    return d


def dict_to_state(d: Dict[str, Any]) -> BaseEntanglement:
    """Reconstruct an entanglement model object from a serialized dict."""
    cls = d.get("class")
    name = d.get("name")
    is_decoherenced = d.get("is_decoherenced", False)

    if cls == "WernerStateEntanglement":
        epr = WernerStateEntanglement(name=name)
        epr.w = float(d.get("w", 1.0))
    elif cls == "BellStateEntanglement":
        epr = BellStateEntanglement(name=name, p_swap=float(d.get("p_swap", 1.0)))
        epr.fidelity = float(d.get("fidelity", 1.0))
    elif cls == "MixedStateEntanglement":
        epr = MixedStateEntanglement(name=name)
        epr.fidelity = float(d.get("fidelity", 1.0))
        epr.b = float(d.get("b", 0.0))
        epr.c = float(d.get("c", 0.0))
        epr.d = float(d.get("d", 0.0))
        epr.normalized()
    else:
        raise ValueError(f"Unknown entanglement class: {cls}")

    epr.is_decoherenced = is_decoherenced
    epr.src = d.get("src")
    epr.dst = d.get("dst")
    epr.transmit_id = d.get("transmit_id")
    return epr