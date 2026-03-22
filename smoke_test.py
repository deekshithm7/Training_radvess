"""
smoke_test.py — fast verification of the RAVDESS pipeline.
Checks: dataset loading, DataLoader, model forward pass.
Does NOT require extracted audio .npy files — uses synthetic tensors.
Run: python smoke_test.py
"""

import sys, os, yaml
import torch
import numpy as np

# ── ensure project root is on path ───────────────────────────
sys.path.insert(0, os.path.abspath("."))

print("=" * 55)
print("  RAVDESS Pipeline Smoke Test")
print("=" * 55)

# 1. Config
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)
print(f"\n[1/4] ✅  config.yaml loaded — {cfg['model']['num_classes']} classes")

# 2. Model instantiation + shape check
from models.classifier import MultimodalEmotionModel
model = MultimodalEmotionModel(cfg)
model.eval()

B, T = 4, 64
audio_dim = cfg["model"]["audio_input_dim"]
dummy_audio = torch.randn(B, T, audio_dim)
dummy_mask  = torch.zeros(B, T, dtype=torch.bool)

with torch.no_grad():
    logits, info = model(dummy_audio, audio_mask=dummy_mask)

assert logits.shape == (B, cfg["model"]["num_classes"]), \
    f"Bad logits shape: {logits.shape}"
print(f"[2/4] ✅  Model forward pass OK — logits shape: {logits.shape}")

# 3. Dataset label map (requires splits to exist)
SPLITS_DIR = cfg["data"]["splits_dir"]
label_path = os.path.join(SPLITS_DIR, "labels.txt")
if os.path.exists(label_path):
    with open(label_path) as f:
        lines = [l for l in f if l.strip()]
    print(f"[3/4] ✅  labels.txt found — {len(lines)} entries")
else:
    print(f"[3/4] ⚠️  labels.txt not found — run create_splits.py first")

# 4. Collate function with synthetic data
from dataset.ravdess_dataset import collate_fn, EMOTION_TO_IDX
batch = [
    {"utt_id": f"dummy_{i}",
     "audio":  torch.randn(np.random.randint(30, 80), audio_dim),
     "label":  torch.tensor(i % 8)}
    for i in range(B)
]
out = collate_fn(batch)
assert out["audio"].shape[0] == B
assert out["label"].shape[0] == B
print(f"[4/4] ✅  collate_fn OK — padded audio: {tuple(out['audio'].shape)}")

print("\n" + "=" * 55)
print("  ✅  All checks passed! Pipeline is ready.")
print("  Next: python preprocessing\\extract_audio.py")
print("        python train.py")
print("=" * 55 + "\n")
