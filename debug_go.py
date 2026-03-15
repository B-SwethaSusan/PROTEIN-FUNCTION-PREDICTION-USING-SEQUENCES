"""Quick debug script to verify GO term extraction and namespace filtering."""
import obonet

g = obonet.read_obo("data/raw/go.obo")
print(f"Total nodes in ontology: {len(g.nodes)}")

test_ids = ["GO:0046782", "GO:0033644", "GO:0005524", "GO:0003677", "GO:0004386"]
for gid in test_ids:
    if gid in g.nodes:
        d = g.nodes[gid]
        name = d.get("name", "?")
        ns = d.get("namespace", "?")
        print(f"  {gid}: name={name}, namespace={ns}")
    else:
        print(f"  {gid}: NOT FOUND")

# Count namespaces
from collections import Counter
ns_counts = Counter()
for node, data in g.nodes(data=True):
    ns_counts[data.get("namespace", "unknown")] += 1
print(f"\nNamespace distribution: {dict(ns_counts)}")

# Now test full pipeline
import gzip
from Bio import SeqIO

dat_gz = "data/raw/uniprot_sprot.dat.gz"
handle = gzip.open(dat_gz, "rt")
mf_count = 0
bp_count = 0
cc_count = 0
total_with_go = 0
total = 0

for i, rec in enumerate(SeqIO.parse(handle, "swiss")):
    if i >= 5000:  # just check first 5000
        break
    total += 1
    refs = [r for r in rec.dbxrefs if r.startswith("GO:")]
    if not refs:
        continue
    total_with_go += 1
    
    for ref in refs:
        go_id = ref.split(":", 1)[1]
        ns = g.nodes.get(go_id, {}).get("namespace", "unknown")
        if ns == "molecular_function":
            mf_count += 1
        elif ns == "biological_process":
            bp_count += 1
        elif ns == "cellular_component":
            cc_count += 1

handle.close()

print(f"\nFirst 5000 records:")
print(f"  Total: {total}")
print(f"  With GO: {total_with_go}")
print(f"  MF annotations: {mf_count}")
print(f"  BP annotations: {bp_count}")
print(f"  CC annotations: {cc_count}")
