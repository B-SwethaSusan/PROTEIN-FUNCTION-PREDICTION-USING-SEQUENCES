"""Test input validation — run various invalid inputs and verify proper error messages."""
import sys
sys.path.insert(0, ".")

from src.validation import validate_sequence, validate_fasta_file, validate_checkpoint_path, SequenceValidationError

def test_case(name, fn, *args, expect_error=True, **kwargs):
    try:
        result = fn(*args, **kwargs)
        if expect_error:
            print(f"  FAIL  {name}: expected error but got success")
        else:
            print(f"  PASS  {name}: {result[0][:40]}... ({len(result[1])} warnings)")
    except SequenceValidationError as e:
        if expect_error:
            print(f"  PASS  {name}")
            print(f"        -> {e}")
        else:
            print(f"  FAIL  {name}: unexpected error: {e}")
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}")

print("=" * 70)
print("INPUT VALIDATION TESTS")
print("=" * 70)

print("\n--- Empty / None inputs ---")
test_case("None input", validate_sequence, None)
test_case("Empty string", validate_sequence, "")
test_case("Whitespace only", validate_sequence, "   \n\t  ")

print("\n--- Too short ---")
test_case("3 residues", validate_sequence, "MKT")

print("\n--- DNA sequences ---")
test_case("DNA sequence", validate_sequence, "ATGCGTACGATCGATCGATCGATCGATCGATCGATCG")
test_case("RNA sequence", validate_sequence, "AUGCGUACGAUCGAUCGAUCGAUCGAUCGAUCGAUCG")
test_case("DNA with N", validate_sequence, "ATGCNNNATGCATGCATGCATGCATGCATGCATGCATGC")

print("\n--- Random text / numbers ---")
test_case("Numbers", validate_sequence, "123456789012345678901234567890")
test_case("English text", validate_sequence, "This is not a protein sequence at all!")
test_case("Mixed garbage", validate_sequence, "AB12CD34EF56GH78IJ90KL12MN34OP")

print("\n--- Invalid characters ---")
test_case("Special chars", validate_sequence, "MKTLLV*&^%$#@!AVTGFGR")

print("\n--- Too many X residues ---")
test_case("50% unknown", validate_sequence, "MXXXXXXXXXXXXXXXXXXXXXXXMXXXXXXXXXXXXXXXXXXXXXXXM")

print("\n--- Valid sequences ---")
test_case("Normal protein", validate_sequence, 
          "MKTLLVAVTGFGRQIGKELVERFALRAHKEAGKIVFCNVNEPTQQGALAEELIQRCK",
          expect_error=False)
test_case("With FASTA header", validate_sequence,
          ">sp|P12345|PROTEIN\nMKTLLVAVTGFGRQIGKELVERFALRAHKEAGK",
          expect_error=False)
test_case("With spaces/numbers", validate_sequence,
          "MKTL LVAV 10 TGFG RQIG 20 KELV ERFA",
          expect_error=False)

print("\n--- Low complexity (warnings) ---")
test_case("Poly-A", validate_sequence, "A" * 100, expect_error=False)

print("\n--- File validation ---")
test_case("Non-existent file", validate_fasta_file, "nonexistent.fasta")
test_case("Non-existent checkpoint", validate_checkpoint_path, "fake_model.pt")

print("\n--- Predict CLI with invalid sequence ---")
import subprocess
result = subprocess.run(
    [sys.executable, "main.py", "predict", 
     "--checkpoint", "fake.pt",
     "--label-encoder", "fake.pkl",
     "--sequence", "ATGCATGCATGCATGCATGCATGCATGCATGCATGC"],
    capture_output=True, text=True
)
print(f"  Exit code: {result.returncode}")
# Show last line of stderr
stderr_lines = [l for l in result.stderr.strip().split("\n") if l.strip()]
if stderr_lines:
    print(f"  Message: {stderr_lines[-1][:100]}")

result2 = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", "fake.pt",
     "--label-encoder", "fake.pkl",
     "--sequence", "hello world this is not a protein"],
    capture_output=True, text=True
)
print(f"\n  Exit code: {result2.returncode}")
stderr_lines2 = [l for l in result2.stderr.strip().split("\n") if l.strip()]
if stderr_lines2:
    print(f"  Message: {stderr_lines2[-1][:120]}")

result3 = subprocess.run(
    [sys.executable, "main.py", "predict",
     "--checkpoint", "fake.pt",
     "--label-encoder", "fake.pkl"],
    capture_output=True, text=True
)
print(f"\n  Exit code: {result3.returncode}")
stderr_lines3 = [l for l in result3.stderr.strip().split("\n") if l.strip()]
if stderr_lines3:
    print(f"  Message: {stderr_lines3[-1][:120]}")

print("\n" + "=" * 70)
print("ALL TESTS COMPLETE")
print("=" * 70)
