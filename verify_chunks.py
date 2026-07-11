"""Check the WROTE edges in the current graph_data.json"""
import json
from pathlib import Path

data = json.loads(Path("artifacts/kg_exports/graph_data.json").read_text(encoding="utf-8"))
wrote_edges = [e for e in data["edges"] if e["relation"] == "WROTE"]
print(f"Total WROTE edges: {len(wrote_edges)}")
print("\nAll WROTE source entities (should be real author names):")
sources = sorted(set(e["source_id"].split("::")[-1] for e in wrote_edges))
for s in sources:
    print(f"  {s}")

print(f"\nTotal nodes: {data['stats']['nodes']}")
print(f"Total edges: {data['stats']['edges']}")
print(f"Stats: {data['stats']['relation_breakdown']}")
