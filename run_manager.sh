#!/usr/bin/env bash
# Start the manager (FastAPI) for the process-based (Docker-free) deployment.
# Run from the repository root. Nodes are launched as OS processes on localhost.
set -euo pipefail
cd "$(dirname "$0")"

export METRICS_DIR="${METRICS_DIR:-./metrics}"
export SECRETS_PATH="${SECRETS_PATH:-./secrets}"
export NODE_PATH="${NODE_PATH:-./node}"
export DATA_PATH="${DATA_PATH:-./data}"
export QUIC_BASE_PORT="${QUIC_BASE_PORT:-4433}"
export MGR_URL="${MGR_URL:-http://127.0.0.1:8000}"
# cores reserved for manager/OS; each node is pinned to one of the remaining cores
export MIXDFL_HOST_RESERVED_CORES="${MIXDFL_HOST_RESERVED_CORES:-4}"

# many node processes each open QUIC sockets
ulimit -n 65535 2>/dev/null || true

exec python -m uvicorn manager.app:app --host 127.0.0.1 --port 8000
