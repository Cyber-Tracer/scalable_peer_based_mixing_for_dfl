"""Process-based node lifecycle (Docker-free).

Replaces manager/utils/docker_utils.py for clusters that do not allow Docker
(e.g. Slurm). Nodes are launched as plain OS processes on localhost. The node
code is unchanged: it already reads its full config from environment variables
and resolves peers via 127.0.0.1:PORT.
"""

import logging
import os
import pickle
import signal
import subprocess
import sys
import threading
import time

from sphinxmix.SphinxParams import SphinxParams

from manager.config import settings
from manager.utils.cert_utils import generate_certificates

logger = logging.getLogger(__name__)

# node_id -> subprocess.Popen
_procs: dict[int, subprocess.Popen] = {}
_procs_lock = threading.Lock()


def generate_keys(n: int) -> None:
    """Generate the Sphinx PKI and the TLS certificates (no Docker needed)."""
    params = SphinxParams()
    group = params.group
    pkiPriv_raw = {}
    pkiPub_raw = {}

    for node_id in range(n):
        x = group.gensecret()
        y = group.expon(group.g, [x])
        pkiPriv_raw[node_id] = (node_id, x.binary(), y.export())
        pkiPub_raw[node_id] = (node_id, y.export())

    os.makedirs(settings.SECRETS_PATH, exist_ok=True)
    with open(os.path.join(settings.SECRETS_PATH, "pki_priv.pkl"), "wb") as f:
        pickle.dump(pkiPriv_raw, f)
    with open(os.path.join(settings.SECRETS_PATH, "pki_pub.pkl"), "wb") as f:
        pickle.dump(pkiPub_raw, f)

    generate_certificates(n, os.path.join(settings.SECRETS_PATH, "certs"))


def _affinity_for(node_id: int, n_nodes: int) -> set[int]:
    """Pin each node to one core when there are enough cores, otherwise share
    the reserved node-core range. Mirrors the old cpuset_cpus logic."""
    reserved = settings.HOST_RESERVED_CORES
    node_cores = settings.NODE_CORES
    if n_nodes > node_cores:
        return set(range(reserved, reserved + node_cores))
    return {reserved + node_id}


def launch_node(node_id: int, n_nodes: int, env_overrides: dict) -> subprocess.Popen:
    """Start one node process with its environment, working dir and CPU affinity."""
    env = os.environ.copy()
    # config broadcast by the manager (already string-valued)
    env.update({k: str(v) for k, v in env_overrides.items()})
    # path wiring that Docker used to provide via mounts
    env["PYTHONPATH"] = settings.NODE_PATH + os.pathsep + env.get("PYTHONPATH", "")
    env["CERT_PATH"] = os.path.join(settings.SECRETS_PATH, "certs")
    env["PKI_PRIV_PATH"] = os.path.join(settings.SECRETS_PATH, "pki_priv.pkl")
    env["PKI_PUB_PATH"] = os.path.join(settings.SECRETS_PATH, "pki_pub.pkl")
    env["DATA_ROOT"] = settings.DATA_PATH
    env["PYTHONUNBUFFERED"] = "1"

    log_dir = os.path.join(settings.SECRETS_PATH, "..", "node_logs")
    os.makedirs(log_dir, exist_ok=True)
    logf = open(os.path.join(log_dir, f"node_{node_id}.log"), "w")

    proc = subprocess.Popen(
        [sys.executable, "main.py"],
        cwd=settings.NODE_PATH,
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # own process group, so we can signal the whole tree
    )
    try:
        os.sched_setaffinity(proc.pid, _affinity_for(node_id, n_nodes))
    except (AttributeError, OSError) as e:  # non-Linux or restricted
        logger.warning("could not set affinity for node %d: %s", node_id, e)

    with _procs_lock:
        _procs[node_id] = proc
    return proc


def stop_all_nodes() -> None:
    """Terminate all tracked node processes (and any that linger)."""
    with _procs_lock:
        procs = list(_procs.items())
        _procs.clear()

    for node_id, proc in procs:
        if proc.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                proc.terminate()
            except ProcessLookupError:
                pass

    deadline = time.time() + 6.0
    for _, proc in procs:
        remaining = max(0.0, deadline - time.time())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
