#!/usr/bin/env bash
#SBATCH --job-name=mixdfl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=120
#SBATCH --mem=150G
#SBATCH --time=08:00:00
#SBATCH --output=mixdfl_%j.log
set -euo pipefail

# --- adjust to your cluster ---
# module load python/3.12
source .venv/bin/activate
ulimit -n 65535 2>/dev/null || true
cd "${SLURM_SUBMIT_DIR:-.}"

# Start the manager in the background.
./run_manager.sh &
MGR_PID=$!
sleep 10

# Drive experiments against http://127.0.0.1:8000 (POST ExperimentConfig to /nodes/start),
# e.g. run the notebooks headless or a batch driver:
#   python experiments/run_batch.py
# The manager spawns N node processes per run and writes CSVs to $METRICS_DIR.

# wait for your driver to finish, then shut the manager down
kill "$MGR_PID" 2>/dev/null || true
