#!/bin/bash
set -e

INVENTORY="ansible/inventory.ini"
RUNS=5

echo "Benchmark 4 nodi..."
uv run src/benchmark.py 4_nodes

echo "Spegnimento secondary 2 e 3..."
ansible -i $INVENTORY 10.0.0.7,10.0.0.8 -m shell -a "cd ~/thesis-project && docker compose stop"
sleep 30

echo "Benchmark 2 nodi..."
uv run src/benchmark.py 2_nodes

echo "Benchmark 1 nodo..."
uv run src/benchmark.py 1_node

echo "Riaccensione secondary 2 e 3..."
ansible -i $INVENTORY 10.0.0.7,10.0.0.8 -m shell -a "cd ~/thesis-project && docker compose start"
sleep 30

echo "Training modelli ML..."
uv run src/train.py --runs $RUNS

echo "Fatto. Risultati in results/"