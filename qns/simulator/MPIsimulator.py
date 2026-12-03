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

import time
from typing import Optional, Type, Dict, Any, List
from qns.simulator.ts import Time, default_accuracy
from qns.simulator.event import Event
from qns.simulator.pool import DefaultEventPool
from qns.simulator.qsm_client import QSMClient
from qns.simulator.local_qsm import LocalQSM
import qns.utils.log as log
from . import ts
from collections import deque
from mpi4py import MPI

default_start_second = 0.0
default_end_second = 60.0
default_lookahead = 0.01

class MPISimulator(object):
    """
    The discrete-event driven parallel simulator core
    This simulator is used in an MPI environment with a conservative synchronization algorithm.
    """
    def __init__(self, 
                 comm: MPI.Comm,
                 start_second: float = default_start_second,
                 end_second: float = default_end_second,
                 accuracy: int = default_accuracy,
                 pool_cls: Type[DefaultEventPool] = DefaultEventPool,
                 pool_kwargs: Optional[Dict[str, Any]] = None,
                 lookahead: float = default_lookahead,
                 qsm_enabled: bool = False,
                 qsm_host: str = "127.0.0.1",
                 qsm_port: int = 9527) -> None:
        """
        Args:
            comm (MPI.Comm): the MPI communicator
            start_second (float): the start second of the simulation
            end_second (float): the end second of the simulation
            accuracy (int): the number of time slots per second
            pool_cls (Type[DefaultEventPool]): the event pool class
            pool_kwargs (Optional[Dict[str, Any]]): the keyword arguments for event pool
            lookahead (float): the lookahead time
            qsm_enabled (bool): enable QSM-based cross-process entanglement management
            qsm_host (str): QSM server hostname
            qsm_port (int): QSM server TCP port
        """
        self.accuracy = comm.bcast(accuracy, root=0)  
        ts.default_accuracy = self.accuracy           

        self.ts: Time = self.time(sec=start_second)
        self.te: Time = self.time(sec=end_second)

        self.event_pool = pool_cls(self.ts, self.te, **(pool_kwargs or {}))
        self.status = {}
        self.total_events = 0

        self.watch_event = {}
        
        self.time_spend: float =0.0 
        self.global_min_time: Time = self.ts
        self.lookahead: Time = self.time(sec=lookahead)
        self.sync_time: Time = min(self.global_min_time+lookahead,self.te)
        self.comm = comm                  
        self.rank = comm.Get_rank()       
        self.size = comm.Get_size()       
        self.InQ: deque[Event] = deque()
        self.OutQ: deque[Event] = deque()
        self.local_time: Time = self.ts
        self._entity_registry: Dict[str, object] = {}

        self.qsm_enabled = qsm_enabled
        self._qsm_client: Optional[QSMClient] = None
        self.qsm: Optional[LocalQSM] = None
        self._qsm_round: int = 0
        self.node_to_rank: Dict[str, int] = {}

        if self.qsm_enabled:
            self._qsm_client = QSMClient(
                host=qsm_host, port=qsm_port, rank=self.rank)
            self._qsm_client.connect()
            self._qsm_client.register(size=self.size)
            self.qsm = LocalQSM(
                rank=self.rank, client=self._qsm_client, simulator=self)

    def register_entity(self, entity) -> None:
        """Register an entity by its name for cross-process event remapping."""
        if entity.name is not None:
            self._entity_registry[entity.name] = entity

    def _remap_event(self, event: Event) -> None:
        """Remap remote entity references in a received event to local entities."""
        if not self._entity_registry:
            return
        for attr_name in ('by', 'dest', 'qchannel', 'cchannel'):
            if hasattr(event, attr_name):
                obj = getattr(event, attr_name)
                if obj is not None and hasattr(obj, 'name') and obj.name is not None:
                    local = self._entity_registry.get(obj.name)
                    if local is not None:
                        setattr(event, attr_name, local)
        if hasattr(event, 'qubit') and event.qubit is not None:
            qubit = event.qubit
            for attr_name in ('src', 'dst'):
                if hasattr(qubit, attr_name):
                    val = getattr(qubit, attr_name)
                    if isinstance(val, str) and val is not None:
                        local = self._entity_registry.get(val)
                        if local is not None:
                            setattr(qubit, attr_name, local)
        if hasattr(event, 'packet') and event.packet is not None:
            pkt = event.packet
            for attr_name in ('src', 'dest'):
                if hasattr(pkt, attr_name):
                    obj = getattr(pkt, attr_name)
                    if obj is not None and hasattr(obj, 'name') and obj.name is not None:
                        local = self._entity_registry.get(obj.name)
                        if local is not None:
                            setattr(pkt, attr_name, local)

    @property
    def local_min_time(self) -> Time:
        '''
        Get the local_min_time of the simulator

        Returns:
            (Time) the current time of the simulator, which is the local_min_time of the simulator
        '''
        if self.OutQ and self.event_pool.event_list:
            valid_ts = [e.t for e in self.OutQ if e.t is not None]
            if valid_ts:
                return min(self.event_pool.min_time, min(valid_ts))
        if not self.OutQ and self.event_pool.event_list:
            return self.event_pool.min_time
        if self.OutQ and not self.event_pool.event_list:
            valid_ts = [e.t for e in self.OutQ if e.t is not None]
            if valid_ts:
                return min(valid_ts)
        if not self.OutQ and not self.event_pool.event_list:
            return self.local_time
    @property
    def current_time(self) -> Time:
        '''
        Get the current time of the simulation

        Returns:
            (Time) the current time
        '''
        return self.local_time
    
    @property
    def tc(self) -> Time:
        """
        The alias of `current_time`
        """
        return self.current_time

    def time(self, time_slot: Optional[int] = None, sec: Optional[float] = None) -> Time:
        """
        Produce a ``Time`` using ``time_slot`` or ``sec``

        Args:
            time_slot (Optional[int]): the time slot
            sec (Optional[float]): the second
        Returns:
            the produced ``Time`` object
        """
        if time_slot is not None:
            return Time(time_slot=time_slot, accuracy=self.accuracy)
        return Time(sec=sec, accuracy=self.accuracy)

    def add_event(self, event: Event) -> None:
        '''
        Add an ``event`` into simulator event pool.
        :param event: the inserting event
        '''
        if self.event_pool.add_event(event):
            self.total_events += 1

    def get_node_rank(self, node_name: str) -> Optional[int]:
        """Return the MPI rank that owns a given node.

        Args:
            node_name: the node's name string

        Returns:
            the MPI rank, or None if the node is not in the mapping
        """
        return self.node_to_rank.get(node_name)

    @property
    def qsm_client(self) -> Optional[QSMClient]:
        """Return the QSM client, or None if QSM is disabled."""
        return self._qsm_client

    def qsm_sync(self) -> None:
        """Perform the QSM synchronization barrier.

        Every worker uploads its locally queued operations (if any) and
        receives the instructions generated by the Global QSM for this rank.
        The Global QSM barriers on the round number so a worker never observes
        a shared state before the peer operation that produced it.
        """
        if not self.qsm_enabled or self.qsm is None:
            return

        any_ops = self.comm.allreduce(
            int(self.qsm.haspending_ops), op=MPI.LOR)
        if not any_ops:
            return

        instructions = self.qsm.flush(self._qsm_round)
        self._qsm_round += 1

        for instr in instructions:
            self.apply_qsm_instruction(instr)

    def apply_qsm_instruction(self, instr: dict) -> None:
        """Apply a single QSM instruction to local simulation state.

        The Global QSM produces two instruction types:

        * ``set_epr`` -- writes the authoritative result of a cross-process
          operation into the affected node's ``EntanglementDistributionApp``
          transmit state;
        * ``set_memory`` -- writes the result into a shared memory slot such as
          ``node:L`` / ``node:R`` (used by ``ConcurrentSwappingApp``).
        """
        from qns.network.protocol.entanglement_distribution import EntanglementDistributionApp
        from qns.simulator.qsm_common import dict_to_state

        if instr.get("type") == "set_memory":
            self.apply_memory_instruction(instr)
            return

        if instr.get("type") != "set_epr":
            log.debug("QSM: ignoring unknown instruction %r", instr.get("type"))
            return

        node_name = instr.get("node")
        transmit_id = instr.get("transmit_id")
        role = instr.get("role")

        entity = self._entity_registry.get(node_name)
        if entity is None:
            log.debug("QSM set_epr: node %s not found in local registry", node_name)
            return

        apps = entity.get_apps(EntanglementDistributionApp)
        if not apps:
            log.debug("QSM set_epr: no EntanglementDistributionApp on node %s", node_name)
            return

        app = apps[0]
        transmit = app.state.get(transmit_id)
        if transmit is None:
            log.debug("QSM set_epr: transmit %s not found on node %s", transmit_id, node_name)
            return

        new_epr = dict_to_state(instr["state"])
        new_epr.transmit_id = transmit_id

        if role == "first":
            app.set_first_epr(new_epr, transmit_id)
        elif role == "second":
            app.set_second_epr(new_epr, transmit_id)

        log.debug("QSM set_epr: node=%s role=%s epr=%s",
                  node_name, role, new_epr.name)

    def apply_memory_instruction(self, instr: dict) -> None:
        from qns.simulator.qsm_common import dict_to_state

        entity = self._entity_registry.get(instr.get("node"))
        if entity is None or not getattr(entity, "memories", None):
            log.debug("QSM set_memory: node %s not found in local registry",
                      instr.get("node"))
            return

        memory = entity.memories[0]
        key = f"{entity.name}:{instr.get('side')}"
        if memory.get(key) is not None:
            memory.read(key)

        new_epr = dict_to_state(instr["state"])
        new_epr.name = key
        new_epr.far = self._entity_registry.get(instr.get("far"))
        new_epr.ED = instr.get("ed")
        if not memory.write(new_epr):
            log.debug("QSM set_memory: memory full at %s", entity.name)

    def run(self) -> None:
        '''
        Run the parallel simulation
        '''
        log.debug("simulation started.")

        trs = time.time()

        while self.local_time < self.te:
            #Communicating phase
            local_slot = self.local_min_time.time_slot              
            global_slot = self.comm.allreduce(local_slot, op=MPI.MIN)  
            self.global_min_time = Time(time_slot=global_slot)    
            self.sync_time = min(self.global_min_time+self.lookahead,self.te)
            
            send_bufs: dict[int, list[Event]] = {}
            for event in self.OutQ:
                dest = event.dest_rank
                if dest is None or dest == self.rank:
                    self.event_pool.add_event(event)   
                else:
                    send_bufs.setdefault(dest, []).append(event)
            my_counts = [len(send_bufs.get(r, [])) for r in range(self.size)]
            all_counts = self.comm.allgather(my_counts)
            
            sends = []
            for dest, events in send_bufs.items():
                for event in events:
                    req = self.comm.isend(event, dest=dest, tag=0)
                    sends.append(req)
                    
            recvs = []
            for src in range(self.size):
                if src == self.rank:
                    continue
                count = all_counts[src][self.rank] 
                for _ in range(count):
                    req = self.comm.irecv(source=src, tag=0)
                    recvs.append(req)
                    
            for req in sends:
                req.wait()           
            for req in recvs:
                event = req.wait()   
                self.InQ.append(event)
            self.OutQ.clear()
            for event in self.InQ:
                self._remap_event(event)
                self.add_event(event)
            self.InQ.clear()
            if self.global_min_time >= self.te:
                break
            #computing phase
            while True:
                event = self.event_pool.next_event()
                if event is None:
                    break
                if event.t >= self.sync_time:
                    self.event_pool.add_event(event)       
                    break
                self.local_time = event.t                  
                if event.is_canceled:
                    continue
                event.invoke()                             
                monitor_list = self.watch_event.get(event.__class__, [])
                for m in monitor_list:
                    m.handle(event)
            self.local_time = self.sync_time
            self.event_pool.tc = self.local_time
            self.qsm_sync()

        tre = time.time()
        self.time_spend = tre - trs
        log.debug("simulation finished.")

        if self.qsm_enabled and self._qsm_client is not None:
            if self.rank == 0:
                try:
                    self._qsm_client.shutdown()
                except Exception:
                    pass
            self._qsm_client.close()

        if tre - trs == 0:
            log.debug(f"runtime {tre - trs}, {self.total_events} events,\
                sim_time {self.te.sec - self.ts.sec}, xINF")
        else:
            log.debug(f"runtime {tre - trs}, {self.total_events} events,\
                sim_time {self.te.sec - self.ts.sec}, x{(self.te.sec - self.ts.sec)/(tre-trs)}")