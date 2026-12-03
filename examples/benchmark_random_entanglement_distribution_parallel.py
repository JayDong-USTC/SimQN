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
Random end-to-end entanglement distribution on a 1024-node AS network.


Serial mode (also serves as the parallel baseline):
    python examples/benchmark_random_on_as_parallel.py

Parallel mode (the Global QSM server is started automatically):
    mpiexec -n 4 python examples/benchmark_random_on_as_parallel.py --parallel

``--op-balance`` adds the per-rank QSM-operation load balance term to
``FlowAwarePartitioner`` (default 0.0 keeps pure flow-aware partitioning):
    mpiexec -n 4 python examples/benchmark_random_on_as_parallel.py --parallel \
        --op-balance 200

    total speedup      = serial wall time / parallel max wall time
    simulation speedup = serial sim time / parallel max sim time
"""

import argparse
import json
import logging
import os
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from qns.network import QuantumNetwork
from qns.network.protocol.entanglement_distribution import (
    EntanglementDistributionApp,
)
from qns.network.requests import Request
from qns.network.route.dijkstra_heap import DijkstraRouteAlgorithmHeap
from qns.network.topology.realtopo import GMLTopology
from qns.network.topology.topo import ClassicTopology
from qns.simulator.simulator import Simulator
from qns.utils.rnd import set_seed
import qns.utils.log as log


NODES = 1000
SEND_RATE = 30
SIM_SECONDS = 10.0
DEFAULT_SEED = 42
LINK_LENGTH = 50_000.0
LIGHT_SPEED = 299_792_458.0
ACCURACY = 1_000_000_000
LOOKAHEAD_RATIO = 0.95
MEMORY_CAPACITY = 300
INIT_FIDELITY = 0.99

QSM_DEFAULT_HOST = "127.0.0.1"
QSM_DEFAULT_PORT = 9527

AS_GML_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AS1024.gml")


def _link_delay(link_length: float) -> float:
    return link_length / LIGHT_SPEED


def _lookahead(link_length: float) -> float:
    return LOOKAHEAD_RATIO * _link_delay(link_length)


def _build_network(node_count: int, link_length: float) -> QuantumNetwork:
    delay = _link_delay(link_length)
    topo = GMLTopology(
        file_path=AS_GML_PATH,
        nodes_apps=[],
        qchannel_args={"delay": delay, "drop_rate": 0.0,
                       "bandwidth": 1_000_000_000},
        cchannel_args={"delay": delay},
        memory_args=[{"capacity": MEMORY_CAPACITY,
                      "decoherence_rate": 0.0}],
    )
    net = QuantumNetwork(
        topo=topo,
        classic_topo=ClassicTopology.Follow,
        route=DijkstraRouteAlgorithmHeap(),
    )
    net.build_route()
    return net


def _make_flows(net: QuantumNetwork, count: int,
                seed: int) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    names = [node.name for node in net.nodes]
    total = min(count, len(names))
    flows: List[Tuple[str, str]] = []
    for index in range(total):
        src_name = names[index]
        dst_name = names[rng.randrange(len(names))]
        while dst_name == src_name:
            dst_name = names[rng.randrange(len(names))]
        flows.append((src_name, dst_name))
    return flows


def _flow_paths(net: QuantumNetwork,
                flows: List[Tuple[str, str]]) -> List[List[str]]:
    node_by_name = {node.name: node for node in net.nodes}
    paths: List[List[str]] = []
    for src_name, dst_name in flows:
        result = net.query_route(node_by_name[src_name],
                                 node_by_name[dst_name])
        if result:
            paths.append([node.name for node in result[0][2]])
    return paths


def _flow_load(flow_paths: List[List[str]], mapping: Dict[str, int],
               size: int) -> List[int]:
    weights = [0] * size
    for path in flow_paths:
        for name in dict.fromkeys(path):
            weights[mapping[name]] += 1
    return weights


def _add_requests(net: QuantumNetwork, flows: List[Tuple[str, str]],
                  send_rate: float) -> None:
    node_by_name = {node.name: node for node in net.nodes}
    for src_name, dst_name in flows:
        request = Request(src=node_by_name[src_name],
                          dest=node_by_name[dst_name],
                          attr={"send_rate": send_rate})
        node_by_name[src_name].add_request(request)


def _install_apps(nodes: List[Any], apps: List[Any]) -> None:
    for node in nodes:
        app = EntanglementDistributionApp(init_fidelity=INIT_FIDELITY)
        node.add_apps(app)
        apps.append(app)


def run_serial(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)

    wall_start = time.perf_counter()
    build_start = time.perf_counter()
    net = _build_network(args.nodes, args.link_length)
    flows = _make_flows(net, args.nodes, args.seed)
    build_time = time.perf_counter() - build_start

    install_start = time.perf_counter()
    sim = Simulator(0, args.seconds, accuracy=ACCURACY)
    log.install(sim)
    _add_requests(net, flows, args.send_rate)
    apps: List[Any] = []
    _install_apps(net.nodes, apps)
    net.install(sim)
    install_time = time.perf_counter() - install_start

    run_start = time.perf_counter()
    sim.run()
    run_time = time.perf_counter() - run_start
    wall_time = time.perf_counter() - wall_start

    result = {
        "ranks": 1,
        "nodes": len(net.nodes),
        "links": len(net.qchannels),
        "flows": len(flows),
        "success": sum(len(app.success) for app in apps),
        "wall_time": wall_time,
        "build_time": build_time,
        "install_time": install_time,
        "run_time": run_time,
        "events": sim.total_events,
        "per_rank_run": [run_time],
    }
    _print_result("SERIAL", result)
    return result


def _partition_stats(net: QuantumNetwork, partition: Dict[str, int],
                     size: int) -> Tuple[List[int], int]:
    sizes = [0] * size
    for rank in partition.values():
        if 0 <= rank < size:
            sizes[rank] += 1
    cut = 0
    for channel in net.qchannels:
        owners = {partition.get(node.name) for node in channel.node_list}
        if len(owners) > 1:
            cut += 1
    return sizes, cut


def _simulator_class():
    from qns.simulator.MPIsimulator import MPISimulator

    class _BenchSimulator(MPISimulator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rounds = 0
            self.qsm_sync_time = 0.0

        def qsm_sync(self) -> None:
            self.rounds += 1
            start = time.perf_counter()
            try:
                super().qsm_sync()
            finally:
                self.qsm_sync_time += time.perf_counter() - start

    return _BenchSimulator


def run_parallel(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    from mpi4py import MPI
    from qns.network.partition import SubnetManager
    from qns.network.partition.partition import FlowAwarePartitioner

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    set_seed(args.seed)

    wall_start = time.perf_counter()
    build_start = time.perf_counter()
    net = _build_network(args.nodes, args.link_length)
    flows = _make_flows(net, args.nodes, args.seed)
    if rank == 0:
        flow_paths = _flow_paths(net, flows)
        partitioner = FlowAwarePartitioner(
            flow_paths, seed=args.seed, op_balance=args.op_balance)
        mapping = partitioner.partition(net.nodes, size)
        op_weights = _flow_load(flow_paths, mapping, size)
        cross_flows = sum(
            1 for path in flow_paths
            if len({mapping.get(name) for name in path}) > 1)
        payload = (sorted(mapping.items()), op_weights, cross_flows)
    else:
        payload = None
    mapping_items, op_weights, cross_flows = comm.bcast(payload, root=0)
    partition = dict(mapping_items)
    build_time = time.perf_counter() - build_start

    install_start = time.perf_counter()
    simulator_cls = _simulator_class()
    sim = simulator_cls(
        comm=comm,
        start_second=0,
        end_second=args.seconds,
        accuracy=ACCURACY,
        lookahead=_lookahead(args.link_length),
        qsm_enabled=True,
        qsm_host=args.qsm_host,
        qsm_port=args.qsm_port,
    )
    log.install(sim)
    _add_requests(net, flows, args.send_rate)
    manager = SubnetManager(
        net.nodes, net.qchannels, net.cchannels, partition, rank, sim)
    apps: List[Any] = []
    for node in net.nodes:
        app = EntanglementDistributionApp(init_fidelity=INIT_FIDELITY)
        manager.add_app(node.name, app)
        apps.append(app)
    install_time = time.perf_counter() - install_start

    run_start = time.perf_counter()
    sim.run()
    run_time = time.perf_counter() - run_start
    wall_time = time.perf_counter() - wall_start

    local_success = sum(len(app.success) for app in apps)
    all_wall = comm.gather(wall_time, root=0)
    all_run = comm.gather(run_time, root=0)
    all_events = comm.gather(sim.total_events, root=0)
    all_success = comm.reduce(local_success, op=MPI.SUM, root=0)

    if rank != 0:
        return None

    sizes, cut = _partition_stats(net, partition, size)
    result = {
        "ranks": size,
        "nodes": len(net.nodes),
        "links": len(net.qchannels),
        "flows": len(flows),
        "success": all_success,
        "wall_time": max(all_wall) if all_wall else wall_time,
        "build_time": build_time,
        "install_time": install_time,
        "run_time": max(all_run) if all_run else run_time,
        "events": sum(all_events),
        "per_rank_run": list(all_run),
        "rounds": sim.rounds,
        "qsm_sync_time": sim.qsm_sync_time,
        "partition_sizes": sizes,
        "cross_links": cut,
        "op_weights": op_weights,
        "cross_flows": cross_flows,
    }
    _print_result("PARALLEL", result)
    return result


def _print_result(tag: str, result: Dict[str, Any]) -> None:
    print(f"[{tag:<8}] ranks={result['ranks']:>2}  nodes={result['nodes']:>5}  "
          f"links={result['links']:>5}  flows={result['flows']:>5}  "
          f"wall={result['wall_time']:>8.3f}s  "
          f"build={result['build_time']:>7.3f}s  "
          f"sim={result['run_time']:>8.3f}s  events={result['events']:>8}  "
          f"success={result['success']:>7} EPRs")
    if result.get("partition_sizes"):
        print(f"           partitions={result['partition_sizes']}  "
              f"cross-subnet links={result['cross_links']}/{result['links']}")
    if result.get("op_weights"):
        print(f"           op-load={result['op_weights']}  "
              f"cross flows={result['cross_flows']}/{result['flows']}")
    if len(result.get("per_rank_run", [])) > 1:
        print(f"           per-rank sim: "
              + ", ".join(f"{value:.3f}"
                          for value in result["per_rank_run"]))
    if result.get("rounds"):
        print(f"           sync rounds={result['rounds']}  "
              f"QSM barrier={result['qsm_sync_time']:.3f}s")


def _print_speedup(serial: Dict[str, Any], parallel: Dict[str, Any]) -> None:
    wall_speedup = (serial["wall_time"] / parallel["wall_time"]
                    if parallel["wall_time"] > 0 else float("inf"))
    sim_speedup = (serial["run_time"] / parallel["run_time"]
                   if parallel["run_time"] > 0 else float("inf"))
    print()
    print("=" * 78)
    print("Speedup")
    print("-" * 78)
    print(f"  total wall time  : {serial['wall_time']:.3f}s / "
          f"{parallel['wall_time']:.3f}s = {wall_speedup:.3f}x")
    print(f"  simulation only  : {serial['run_time']:.3f}s / "
          f"{parallel['run_time']:.3f}s = {sim_speedup:.3f}x")
    print(f"  setup            : build {serial['build_time']:.3f}s / "
          f"{parallel['build_time']:.3f}s, "
          f"install {serial['install_time']:.3f}s / "
          f"{parallel['install_time']:.3f}s")
    if serial["success"] != parallel["success"]:
        print(f"  WARNING: success count differs "
              f"(serial {serial['success']} vs parallel {parallel['success']})")
    print(f"  events           : {serial['events']} / {parallel['events']}")
    print("=" * 78)


def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_port(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(host, port):
            return
        time.sleep(0.1)
    raise RuntimeError(
        f"QSM server did not start on {host}:{port} within {timeout:.0f}s")


def _shutdown_listener(host: str, port: int, timeout: float = 2.0) -> None:
    payload = json.dumps({"type": "shutdown"}).encode("utf-8")
    header = struct.Struct(">I")
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.sendall(header.pack(len(payload)) + payload)
    except OSError:
        pass


def _start_qsm_server(host: str, port: int) -> Optional[subprocess.Popen]:
    if _port_open(host, port):
        _shutdown_listener(host, port)
        deadline = time.time() + 10.0
        while time.time() < deadline and _port_open(host, port):
            time.sleep(0.1)
        if _port_open(host, port):
            raise RuntimeError(
                f"a process is listening on {host}:{port} but did not shut down")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    env["MPI4PY_RC_INITIALIZE"] = "0"
    proc = subprocess.Popen(
        [sys.executable, "-m", "qns.simulator.qsm_server"],
        cwd=repo_root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_for_port(host, port)
    return proc


def _stop_qsm_server(proc: Optional[subprocess.Popen],
                     host: str, port: int) -> None:
    if proc is None:
        return
    _shutdown_listener(host, port)
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def _run_serial_subprocess(args: argparse.Namespace) -> Dict[str, Any]:
    fd, path = tempfile.mkstemp(prefix="qns-as-baseline-", suffix=".json")
    os.close(fd)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["MPI4PY_RC_INITIALIZE"] = "0"
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--nodes", str(args.nodes),
        "--send-rate", str(args.send_rate),
        "--seconds", str(args.seconds),
        "--seed", str(args.seed),
        "--link-length", str(args.link_length),
        "--_result-json", path,
    ]
    try:
        subprocess.run(cmd, cwd=repo_root, env=env, check=True)
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Random end-to-end entanglement distribution on an AS "
                    "topology: serial vs MPI speedup")
    parser.add_argument("--parallel", action="store_true",
                        help="run with MPI (launch with mpiexec)")
    parser.add_argument("--nodes", type=int, default=NODES,
                        help=f"number of flows, one per source node "
                             f"(default: {NODES})")
    parser.add_argument("--send-rate", type=float, default=SEND_RATE,
                        help=f"EPR generation rate per flow (default: {SEND_RATE})")
    parser.add_argument("--seconds", type=float, default=SIM_SECONDS,
                        help=f"simulated seconds of flows (default: {SIM_SECONDS})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--link-length", type=float, default=LINK_LENGTH,
                        help=f"link length in metres (default: {LINK_LENGTH})")
    parser.add_argument("--op-balance", type=float, default=0.0,
                        help="weight of the per-rank op-load balance term in "
                             "the partitioner energy (default: 0.0)")
    parser.add_argument("--qsm-host", type=str, default=QSM_DEFAULT_HOST,
                        help=f"QSM server host (default: {QSM_DEFAULT_HOST})")
    parser.add_argument("--qsm-port", type=int, default=QSM_DEFAULT_PORT,
                        help=f"QSM server port (default: {QSM_DEFAULT_PORT})")
    parser.add_argument("--no-start-qsm-server", action="store_true",
                        help="require an already running Global QSM server")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="do not run the serial baseline inside the MPI job")
    parser.add_argument("--_result-json", type=str, default=None,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    log.logger.setLevel(logging.WARNING)

    if args.nodes < 4:
        parser.error("--nodes must be at least 4")
    if args.send_rate <= 0 or args.seconds <= 0:
        parser.error("--send-rate and --seconds must be positive")
    if args.link_length <= 0:
        parser.error("--link-length must be positive")
    if _lookahead(args.link_length) < 2.0 / ACCURACY:
        parser.error("--link-length is too small for a conservative lookahead")

    if not args.parallel:
        result = run_serial(args)
        if args._result_json:
            _write_json(args._result_json, result)
        else:
            print()
            print("Run the parallel benchmark with:")
            print(f"  mpiexec -n 4 python {sys.argv[0]} --parallel")
            print()
            print("Speedup = serial wall time / parallel max wall time")
        return

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size < 2:
        if rank == 0:
            print("the parallel benchmark needs at least 2 ranks",
                  file=sys.stderr)
        comm.Abort(1)

    serial: Optional[Dict[str, Any]] = None
    if not args.skip_baseline:
        if rank == 0:
            try:
                serial = _run_serial_subprocess(args)
                print()
            except Exception as exc:
                print(f"serial baseline failed: {exc}", file=sys.stderr)
                comm.Abort(1)
        serial = comm.bcast(serial, root=0)

    qsm_proc: Optional[subprocess.Popen] = None
    if args.no_start_qsm_server:
        if rank == 0:
            _wait_for_port(args.qsm_host, args.qsm_port)
    else:
        if rank == 0:
            try:
                qsm_proc = _start_qsm_server(args.qsm_host, args.qsm_port)
            except Exception as exc:
                print(f"failed to start QSM server: {exc}",
                      file=sys.stderr)
                comm.Abort(1)
        comm.Barrier()
        _wait_for_port(args.qsm_host, args.qsm_port)

    try:
        parallel = run_parallel(args)
    except BaseException:
        traceback.print_exc()
        if rank == 0:
            _stop_qsm_server(qsm_proc, args.qsm_host, args.qsm_port)
        comm.Abort(1)
    finally:
        comm.Barrier()
        if rank == 0:
            _stop_qsm_server(qsm_proc, args.qsm_host, args.qsm_port)

    if rank == 0 and parallel is not None and serial is not None:
        _print_speedup(serial, parallel)


if __name__ == "__main__":
    main()
