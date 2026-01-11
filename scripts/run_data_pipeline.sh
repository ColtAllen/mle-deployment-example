#!/bin/bash
set -euo pipefail

echo "=== Starting Data Pipeline ==="

# Step 1: Data ETL
echo ">>> Running data ETL..."
python -m src.data_etl.main
echo ">>> Data ETL complete"

# Step 2: dbt Pipeline
echo ">>> Running dbt pipeline..."
cd /app/dbt

echo ">>> Installing dbt packages..."
dbt deps

echo ">>> Compiling dbt packages..."
dbt compile

echo ">>> Running dbt models..."
dbt run

echo ">>> Running dbt tests..."
dbt test

echo "=== Data Pipeline Complete ==="
