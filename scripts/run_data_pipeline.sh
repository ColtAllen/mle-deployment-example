#!/bin/bash
set -euo pipefail

echo "=== Starting Data Pipeline ==="

# Step 1: Data Simulation
echo ">>> Running data simulation..."
python -m src.data_sim.main
echo ">>> Data simulation complete"

# Step 2: dbt Pipeline
echo ">>> Running dbt pipeline..."
cd /app/dbt

echo ">>> Installing dbt packages..."
dbt deps

echo ">>> Running dbt models..."
dbt run

echo ">>> Running dbt tests..."
dbt test

echo "=== Data Pipeline Complete ==="
