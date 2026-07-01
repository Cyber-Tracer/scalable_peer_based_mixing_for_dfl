# Process-based (Docker-free) deployment

This is the `mixdfl-process` variant of the prototype, for clusters (e.g. Slurm)
that do not allow Docker. Nodes run as plain OS processes on localhost instead of
containers. The node code is essentially unchanged: it already reads its full
config from environment variables and resolves peers via `127.0.0.1:PORT`.

## What changed vs the Docker version
- `manager/utils/process_utils.py` (new): `generate_keys` (no Docker), `launch_node`
  (subprocess.Popen + `os.sched_setaffinity` CPU pinning), `stop_all_nodes` (signal the
  process groups).
- `manager/services/node_service.py`: launches subprocesses instead of containers; no
  Docker client.
- `manager/services/metrics_service.py`: CPU/RSS now come from `/proc/<pid>` (per process)
  instead of container cgroups, using the same value units, so downstream analysis is
  unchanged. No Docker import.
- `node/communication/sphinx/key_store.py`: PKI paths read from `PKI_PRIV_PATH` /
  `PKI_PUB_PATH` (set by the launcher) instead of the hardcoded `/config/...`.
- `manager/utils/docker_utils.py` is left in place but unused.

Path wiring the launcher provides (previously Docker mounts): `PYTHONPATH=./node`,
`CERT_PATH=./secrets/certs`, `PKI_PRIV_PATH`/`PKI_PUB_PATH=./secrets/pki_*.pkl`,
`DATA_ROOT=./data`. Per-node QUIC port = `QUIC_BASE_PORT + node_id`.

## Setup
Single virtualenv shared by manager and nodes (they run in the same env).

```bash
python3 -m venv .venv        # Python 3.12+ recommended; relax pins if 3.14 is unavailable
source .venv/bin/activate
pip install -U pip
pip install -r requirements-process.txt   # manager + node deps merged, single torch (CPU)
```

`requirements-process.txt` merges the top-level `requirements.txt` (manager/controller)
and `node/requirements.txt` (nodes) into one file, pins a single `torch==2.11.0+cpu`
(plus `torchvision==0.26.0+cpu`), and drops `docker` since the process variant launches
OS processes rather than containers. There is no `manager/requirements.txt`; if you
prefer the two source files, install both (`pip install -r requirements.txt -r
node/requirements.txt`) and reconcile the torch pin to 2.11.0+cpu.

System: raise the open-file limit (`ulimit -n 65535`) for large N.

## Run
```bash
./run_manager.sh            # starts the FastAPI manager on 127.0.0.1:8000
# then drive experiments by POSTing an ExperimentConfig to /nodes/start
# (the existing experiments/*.ipynb notebooks, or a batch driver)
```
On Slurm, submit `slurm_job.sh` (one node, ~120 cores, 150 GB). With 120 cores reserve
~4 for the manager and pin up to ~116 node processes one core each (matches the paper's
"one vCPU per node"). For N greater than the available cores the launcher shares the
node-core range.

## Notes / limitations
- No process isolation; a crashed node is just a dead peer (handled by resend / UNREACHABLE).
- CPU/memory metrics are per-process from `/proc`; absolute scale matches the old collector.
- Everything is localhost, no root needed.
