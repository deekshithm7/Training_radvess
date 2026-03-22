# preprocessing/check_data.py
# ============================================================
#  STEP 1 — Verifies RAVDESS dataset structure.
#
#  RAVDESS filename format (7 fields, dash-separated):
#    Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
#
#  Example: 03-01-06-01-01-01-12.wav
#    03 = Audio-only speech
#    01 = Speech
#    06 = Fearful (emotion code 1–8)
#    01 = Normal intensity
#    01 = Statement 1
#    01 = 1st repetition
#    12 = Actor 12
#
#  Expected layout: data/raw/Actor_01/ … data/raw/Actor_24/
#  Run:  python preprocessing\check_data.py
# ============================================================

import os
from collections import Counter

RAW_DIR = "data/raw"

# RAVDESS emotion mapping (1-indexed in filename)
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

print("=" * 65)
print("  RAVDESS Dataset Check")
print("=" * 65)

total_files  = 0
emotion_cnts = Counter()
actor_cnts   = Counter()
bad_files    = []

for actor_num in range(1, 25):
    actor_dir = os.path.join(RAW_DIR, f"Actor_{actor_num:02d}")
    if not os.path.exists(actor_dir):
        print(f"❌  Actor_{actor_num:02d} NOT FOUND at: {os.path.abspath(actor_dir)}")
        continue

    wav_files = [f for f in os.listdir(actor_dir)
                 if f.endswith(".wav") and not f.startswith("._")]

    actor_emotion = Counter()
    for fname in wav_files:
        stem   = os.path.splitext(fname)[0]
        parts  = stem.split("-")
        if len(parts) != 7:
            bad_files.append(fname)
            continue
        emo_code = parts[2]
        emotion_cnts[EMOTION_MAP.get(emo_code, f"unk_{emo_code}")] += 1
        actor_emotion[EMOTION_MAP.get(emo_code, f"unk_{emo_code}")] += 1

    actor_cnts[f"Actor_{actor_num:02d}"] = len(wav_files)
    total_files += len(wav_files)

    icon = "✅" if len(wav_files) > 0 else "❌"
    print(f"  {icon}  Actor_{actor_num:02d} : {len(wav_files):3d} files")

print("\n" + "=" * 65)
print(f"  Total WAV files  : {total_files}")
print(f"  Actors found     : {sum(1 for v in actor_cnts.values() if v > 0)}/24")
print(f"\n  Emotion distribution:")
for emo, cnt in sorted(emotion_cnts.items(), key=lambda x: x[0]):
    print(f"    {emo:<12s}: {cnt:4d}")

if bad_files:
    print(f"\n  ⚠️  Malformed filenames ({len(bad_files)}): {bad_files[:5]}")

print("=" * 65)

if total_files >= 24 and not bad_files:
    print("\n  ✅  All good! Run next:")
    print("      python preprocessing\\create_splits.py\n")
else:
    print("\n  ❌  Issues found — check paths above.")
    print("  Expected: data/raw/Actor_01/ … data/raw/Actor_24/")
    print("  Each actor should have 60 WAV files.\n")
