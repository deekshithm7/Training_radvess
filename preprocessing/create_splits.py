# preprocessing/create_splits.py
# ============================================================
#  STEP 2 — Creates train / val / test split files for RAVDESS.
#
#  Strategy: Leave-One-Speaker-Out (LOSO)
#    - Test  : Actors 23 & 24  (held-out, never seen in training)
#    - Val   : 10% of remaining actors (random utterance split)
#    - Train : remaining 90%
#
#  RAVDESS filename: 03-01-06-01-01-01-12.wav
#    field[2] = emotion (01…08)
#    field[6] = actor   (01…24)
#
#  Saves:
#    data/splits/train_ids.txt
#    data/splits/val_ids.txt
#    data/splits/test_ids.txt
#    data/splits/labels.txt    ← stem → emotion_name
#
#  Run:  python preprocessing\create_splits.py
# ============================================================

import os
import random
from collections import Counter

RAW_DIR    = "data/raw"
SPLITS_DIR = "data/splits"
SEED       = 42
VAL_RATIO  = 0.1

# Actors 23 & 24 are the held-out test speakers
TEST_ACTORS = {23, 24}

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


def collect_all_samples():
    """
    Walk data/raw/Actor_01/ … Actor_24/ and decode every .wav filename.
    Returns list of (stem, emotion_name, actor_id).
    """
    samples = []
    for actor_num in range(1, 25):
        actor_dir = os.path.join(RAW_DIR, f"Actor_{actor_num:02d}")
        if not os.path.exists(actor_dir):
            print(f"  ⚠️  Not found: {actor_dir}")
            continue
        for fname in os.listdir(actor_dir):
            if not fname.endswith(".wav") or fname.startswith("._"):
                continue
            stem  = os.path.splitext(fname)[0]
            parts = stem.split("-")
            if len(parts) != 7:
                continue
            emo_code = parts[2]
            actor_id = int(parts[6])
            emotion  = EMOTION_MAP.get(emo_code)
            if emotion is None:
                continue
            samples.append((stem, emotion, actor_id))
    return samples


def create_splits():
    os.makedirs(SPLITS_DIR, exist_ok=True)

    print("\n  Collecting RAVDESS samples …")
    samples = collect_all_samples()
    print(f"  Total samples : {len(samples)}")
    print(f"  Emotion dist  : {dict(Counter(e for _, e, _ in samples))}")

    test  = [(s, e) for s, e, a in samples if a in TEST_ACTORS]
    other = [(s, e) for s, e, a in samples if a not in TEST_ACTORS]

    random.seed(SEED)
    random.shuffle(other)
    n_val  = int(len(other) * VAL_RATIO)
    val    = other[:n_val]
    train  = other[n_val:]

    print()
    for name, split in [("train", train), ("val", val), ("test", test)]:
        ids_path = os.path.join(SPLITS_DIR, f"{name}_ids.txt")
        with open(ids_path, "w", encoding="utf-8") as f:
            f.write("\n".join(s for s, _ in split))
        print(f"  ✅  {name:5s}: {len(split):5d} utterances  →  {ids_path}")

    # Label lookup
    label_path = os.path.join(SPLITS_DIR, "labels.txt")
    with open(label_path, "w", encoding="utf-8") as f:
        for s, e, _ in samples:
            f.write(f"{s}\t{e}\n")
    print(f"  ✅  labels.txt : {len(samples)} entries → {label_path}")

    print("\n  Run next:")
    print("      python preprocessing\\extract_audio.py\n")


if __name__ == "__main__":
    create_splits()
