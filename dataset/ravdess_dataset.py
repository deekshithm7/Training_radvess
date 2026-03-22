# dataset/ravdess_dataset.py
# ============================================================
#  PyTorch Dataset for RAVDESS — loads pre-extracted .npy files.
#
#  Used by train.py and evaluate.py:
#    train_set = RAVDESSDataset("train", ...)
#    loader    = DataLoader(train_set, batch_size=16,
#                           collate_fn=collate_fn)
#
#  RAVDESS emotion codes (field index 2 in filename):
#    01=neutral 02=calm  03=happy    04=sad
#    05=angry   06=fearful 07=disgust 08=surprised
# ============================================================

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

# Emotion string → integer class index (0-based)
EMOTION_TO_IDX = {
    "neutral":   0,
    "calm":      1,
    "happy":     2,
    "sad":       3,
    "angry":     4,
    "fearful":   5,
    "disgust":   6,
    "surprised": 7,
}
IDX_TO_EMOTION = {v: k for k, v in EMOTION_TO_IDX.items()}

NUM_CLASSES = 8
EMOTION_NAMES = [IDX_TO_EMOTION[i] for i in range(NUM_CLASSES)]


def load_label_map(splits_dir: str) -> dict:
    """
    Reads data/splits/labels.txt
    Returns dict: { "03-01-06-01-01-01-12": "fearful", ... }
    """
    label_map = {}
    path = os.path.join(splits_dir, "labels.txt")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split("\t")
                if len(parts) == 2:
                    label_map[parts[0]] = parts[1]
    return label_map


class RAVDESSDataset(Dataset):
    """
    Loads audio embeddings for a given split (train / val / test).

    Args:
        split     : "train", "val", or "test"
        splits_dir: path to data/splits/
        audio_dir : path to data/processed/audio_embeddings/
        cfg       : full config dict (optional)
    """

    def __init__(self, split: str, splits_dir: str, audio_dir: str, cfg=None):
        split_file = os.path.join(splits_dir, f"{split}_ids.txt")
        with open(split_file, encoding="utf-8") as f:
            all_ids = [l.strip() for l in f if l.strip()]

        self.label_map = load_label_map(splits_dir)
        self.audio_dir = audio_dir

        valid, skipped = [], 0
        for uid in all_ids:
            has_audio = os.path.exists(os.path.join(audio_dir, f"{uid}.npy"))
            has_label = uid in self.label_map
            if has_audio and has_label:
                valid.append(uid)
            else:
                skipped += 1

        if skipped > 0:
            print(f"  [{split}] ⚠️  Skipped {skipped} samples "
                  f"(missing audio .npy or label)")
        print(f"  [{split}] ✅  {len(valid)} samples ready")

        self.utt_ids = sorted(valid)

    def __len__(self):
        return len(self.utt_ids)

    def __getitem__(self, idx):
        uid   = self.utt_ids[idx]
        audio = torch.tensor(
            np.load(os.path.join(self.audio_dir, f"{uid}.npy")),
            dtype=torch.float32
        )   # [T_a, 768]

        emotion = self.label_map[uid]
        label   = EMOTION_TO_IDX[emotion]

        return {
            "utt_id": uid,
            "audio":  audio,
            "label":  torch.tensor(label, dtype=torch.long),
        }


def collate_fn(batch):
    """
    Collates samples into a padded batch.

    Returns dict:
      audio      : [B, T_max, 768]
      audio_mask : [B, T_max]  True = padding position
      label      : [B]
      utt_ids    : list[str]
    """
    audios  = [item["audio"]  for item in batch]
    labels  = torch.stack([item["label"]  for item in batch])
    utt_ids = [item["utt_id"] for item in batch]

    audios_padded = pad_sequence(audios, batch_first=True)   # [B, T_max, 768]

    B, T, _ = audios_padded.shape
    audio_mask = torch.zeros(B, T, dtype=torch.bool)
    for i, seq in enumerate(audios):
        audio_mask[i, len(seq):] = True   # True = padding

    return {
        "utt_ids":    utt_ids,
        "audio":      audios_padded,
        "audio_mask": audio_mask,
        "label":      labels,
    }
