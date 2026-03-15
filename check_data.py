import json

t = json.load(open("data/processed/default/train.json"))
v = json.load(open("data/processed/default/val.json"))
te = json.load(open("data/processed/default/test.json"))

print(f"Train: {len(t)}, Val: {len(v)}, Test: {len(te)}")
print(f"Sample keys: {list(t[0].keys())}")
print(f"Sample label_indices: {t[0].get('label_indices', [])[:10]}")
print(f"Sequence length: {len(t[0].get('sequence', ''))}")
