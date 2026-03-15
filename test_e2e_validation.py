"""End-to-end validation test with the real trained model."""
import sys, subprocess

print("=" * 70)
print("END-TO-END VALIDATION WITH TRAINED MODEL")
print("=" * 70)

CKPT = "models/protein_func_pred/checkpoint_epoch3_fmax0.3899.pt"
ENC = "data/processed/default/label_encoder.pkl"

# Test 1: Valid protein sequence (human insulin B-chain)
print("\n--- Test 1: Valid protein (insulin B-chain) ---")
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC,
     "--sequence", "FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
     "--threshold", "0.3", "--top-k", "5"],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stdout.strip().split("\n"):
    print(f"  {line}")
if r.returncode != 0:
    for line in r.stderr.strip().split("\n")[-3:]:
        print(f"  [err] {line}")

# Test 2: DNA sequence (should be rejected)
print("\n--- Test 2: DNA sequence (should reject) ---")
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC,
     "--sequence", "ATGCGTACGATCGATCGATCGATCGATCGATCGATCG"],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stderr.strip().split("\n")[-2:]:
    print(f"  {line}")

# Test 3: Random text (should be rejected)
print("\n--- Test 3: Random text (should reject) ---")
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC,
     "--sequence", "Hello this is not a protein"],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stderr.strip().split("\n")[-2:]:
    print(f"  {line}")

# Test 4: Too short (should be rejected)
print("\n--- Test 4: Too short sequence (should reject) ---")
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC,
     "--sequence", "MKT"],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stderr.strip().split("\n")[-2:]:
    print(f"  {line}")

# Test 5: Numbers only (should be rejected)
print("\n--- Test 5: Numbers only (should reject) ---")
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC,
     "--sequence", "1234567890123456789012345678901234567890"],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stderr.strip().split("\n")[-2:]:
    print(f"  {line}")

# Test 6: Valid real protein — lysozyme (larger sequence)
print("\n--- Test 6: Valid real protein (lysozyme) ---")
lysozyme = (
    "MKALIVLGLVLLSVTVQGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGS"
    "TDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTD"
    "VQAWIRGCRL"
)
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC,
     "--sequence", lysozyme,
     "--threshold", "0.3", "--top-k", "10"],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stdout.strip().split("\n"):
    print(f"  {line}")
if r.returncode != 0:
    for line in r.stderr.strip().split("\n")[-3:]:
        print(f"  [err] {line}")

# Test 7: Missing required args
print("\n--- Test 7: No sequence or fasta (should reject) ---")
r = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", CKPT, "--label-encoder", ENC],
    capture_output=True, text=True
)
print(f"Exit code: {r.returncode}")
for line in r.stderr.strip().split("\n")[-2:]:
    print(f"  {line}")

print("\n" + "=" * 70)
print("END-TO-END TESTS COMPLETE")
print("=" * 70)
