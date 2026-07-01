#!/usr/bin/env bash
# Drive the MixDFL paper run set on a single VM (process deployment, no Docker).
#   pmixoff    : mix-off utility (16/32/64/100, mnist+fashion_mnist+cifar10) -- Nebula baseline
#   pmixon     : mix-on gaps     (mnist/fashion_mnist N=100, cifar10 16/32/64/100)
#   ablation32 : N=32 linking-attack ablation, paper arms (direct/nocover/nodelay/k1/full), E2 trace
#   e2         : N=32 linking-attack K-sweep, O-sweep, compromised-c sweep, E2 trace
# Resumable: runs whose metrics/<name>/ already has a CSV are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

# shellcheck disable=SC1091
[ -d .venv ] && source .venv/bin/activate || true
ulimit -n 65535 2>/dev/null || true

# Reserve cores for manager/OS; each node is pinned to one of the rest.
export MIXDFL_HOST_RESERVED_CORES="${MIXDFL_HOST_RESERVED_CORES:-6}"
# Seeds for the scalability runs (override e.g. RUN_SEEDS=0,1,2 for a quicker pass).
export RUN_SEEDS="${RUN_SEEDS:-0,1,2,3,9}"

# Start the manager in the background.
./run_manager.sh &
MGR_PID=$!
trap 'kill "$MGR_PID" 2>/dev/null || true' EXIT
sleep 10

# Run the suites (edit the list to run a subset).
python experiments/run_batch.py pmixoff pmixon ablation32 e2

echo "Done. Metrics in ./metrics/<run>/, E2 traces in ./e2_trace/<run>/."
echo "Analyze the ablation linking accuracy with:"
echo "  python experiments/e2_attack.py --sweep ./e2_trace --out e2.csv --fig e2.pdf"
