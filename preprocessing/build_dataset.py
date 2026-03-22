# preprocessing/build_dataset.py
# ============================================================
#  Runs all RAVDESS preprocessing steps in sequence.
#  Run:  python preprocessing\build_dataset.py
# ============================================================

import subprocess
import sys

STEPS = [
    ("Verifying RAVDESS dataset",     "preprocessing/check_data.py"),
    ("Creating train/val/test splits", "preprocessing/create_splits.py"),
    ("Extracting audio features",      "preprocessing/extract_audio.py"),
]

print("\n" + "=" * 55)
print("  RAVDESS Preprocessing Pipeline")
print("=" * 55)

for i, (desc, script) in enumerate(STEPS, 1):
    print(f"\n[{i}/{len(STEPS)}] {desc} ...")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\n❌  Failed at step {i}: {script}")
        print("    Fix the error above, then re-run this script.")
        sys.exit(1)

print("\n" + "=" * 55)
print("  ✅  All preprocessing complete!")
print("  Run: python train.py")
print("=" * 55 + "\n")
