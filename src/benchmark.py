import csv
import os
import sys
from extractor import DBExtractor

SCENARIOS = [
    {"name": "1_node",  "uri": "bolt://10.0.0.5:7687"},
    {"name": "2_nodes", "uri": "neo4j://10.0.0.5:7687"},
    {"name": "4_nodes", "uri": "neo4j://10.0.0.5:7687"},
]

USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("DB_PASSWORD")
CSV_PATH = "results/benchmark.csv"


def run_benchmark(scenarios=None):
    if scenarios is None:
        scenarios = SCENARIOS

    results = []
    for scenario in scenarios:
        print(f"\n{scenario['name']}...")
        extractor = DBExtractor(scenario["uri"], USER, PASSWORD)
        try:
            _, elapsed = extractor.extract_chemical_disease()
            results.append({"scenario": scenario["name"], "time_seconds": round(elapsed, 2)})
            print(f"  {round(elapsed, 2)}s")
        except Exception as e:
            print(f"  Failed: {e}")
        finally:
            extractor.close()

    os.makedirs("results", exist_ok=True)
    file_exists = os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 0
    with open(CSV_PATH, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "time_seconds"])
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)

    print(f"\nRisultati salvati in {CSV_PATH}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        name = sys.argv[1]
        filtered = [s for s in SCENARIOS if s["name"] == name]
        if not filtered:
            print(f"Scenario '{name}' non trovato. Usa: 1_node, 2_nodes, 4_nodes")
            sys.exit(1)
        run_benchmark(filtered)
    else:
        run_benchmark()