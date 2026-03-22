# evaluate.py
# ============================================================
#  RAVDESS Speech Emotion Recognition — Evaluation Script
#
#  Run ONCE after training is complete.
#
#  Outputs:
#    • WA  (Weighted Accuracy)
#    • UA  (Unweighted Accuracy / Balanced Accuracy)
#    • Macro F1
#    • Per-class precision / recall / F1
#    • Confusion matrix PNG  → logs/confusion_matrix.png
#    • Results text          → logs/test_results.txt
#
#  Run:  python evaluate.py
# ============================================================

import os
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, accuracy_score, balanced_accuracy_score)
from tqdm import tqdm

from dataset.ravdess_dataset import RAVDESSDataset, collate_fn, EMOTION_NAMES
from models.classifier import MultimodalEmotionModel

# ── Config ────────────────────────────────────────────────────
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = os.path.join(cfg["paths"]["checkpoints"], "best_model.pt")
LOG_DIR   = cfg["paths"]["logs"]
os.makedirs(LOG_DIR, exist_ok=True)

# Pretty-print emotion labels for plots
DISPLAY_NAMES = [e.capitalize() for e in EMOTION_NAMES]

# ── Load test data ────────────────────────────────────────────
print("\n📂  Loading RAVDESS test set (actors 23 & 24) …")
SPLITS_DIR = cfg["data"]["splits_dir"]
AUDIO_DIR  = os.path.join(cfg["data"]["processed_dir"], "audio_embeddings")

test_set = RAVDESSDataset("test", SPLITS_DIR, AUDIO_DIR, cfg=cfg)
test_loader = DataLoader(
    test_set, batch_size=cfg["training"]["batch_size"],
    shuffle=False, collate_fn=collate_fn, num_workers=0
)

# ── Load model ────────────────────────────────────────────────
print(f"\n🤖  Loading model from: {CKPT_PATH}")
checkpoint = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
model      = MultimodalEmotionModel(cfg).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(f"     Checkpoint: epoch {checkpoint['epoch']}, "
      f"val_acc={checkpoint['val_acc']*100:.2f}%")

# ── Inference ─────────────────────────────────────────────────
print(f"\n⚙️   Running inference on {len(test_set)} samples …")
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="  Testing"):
        audio  = batch["audio"].to(DEVICE)
        labels = batch["label"].to(DEVICE)
        a_mask = batch["audio_mask"].to(DEVICE)

        logits, _ = model(audio, audio_mask=a_mask)
        preds     = logits.argmax(dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

# ── Metrics ───────────────────────────────────────────────────
wa = accuracy_score(all_labels, all_preds)
ua = balanced_accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

print("\n" + "=" * 57)
print("  RAVDESS TEST RESULTS (Actors 23 & 24)")
print("=" * 57)
print(f"  Weighted Accuracy   (WA) : {wa*100:.2f}%")
print(f"  Unweighted Accuracy (UA) : {ua*100:.2f}%")
print(f"  Macro F1-Score           : {f1*100:.2f}%")
print("=" * 57)
print("\n  Per-class breakdown:")
print(classification_report(all_labels, all_preds,
                             target_names=DISPLAY_NAMES, digits=4,
                             zero_division=0))

# ── Confusion matrix ──────────────────────────────────────────
cm      = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=DISPLAY_NAMES, yticklabels=DISPLAY_NAMES, ax=axes[0])
axes[0].set_title("Confusion Matrix (Counts)")
axes[0].set_ylabel("True")
axes[0].set_xlabel("Predicted")
plt.setp(axes[0].get_xticklabels(), rotation=30, ha="right")

sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=DISPLAY_NAMES, yticklabels=DISPLAY_NAMES, ax=axes[1])
axes[1].set_title("Confusion Matrix (Normalized)")
axes[1].set_ylabel("True")
axes[1].set_xlabel("Predicted")
plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")

plt.suptitle(
    f"RAVDESS — WA: {wa*100:.2f}%   UA: {ua*100:.2f}%   F1: {f1*100:.2f}%",
    fontsize=13, fontweight="bold"
)
plt.tight_layout()

cm_path = os.path.join(LOG_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
print(f"  📊  Confusion matrix → {cm_path}")

# ── Save results text ─────────────────────────────────────────
results_path = os.path.join(LOG_DIR, "test_results.txt")
with open(results_path, "w") as f:
    f.write("RAVDESS Test Results (Actors 23 & 24)\n")
    f.write("=" * 45 + "\n")
    f.write(f"WA  : {wa*100:.2f}%\n")
    f.write(f"UA  : {ua*100:.2f}%\n")
    f.write(f"F1  : {f1*100:.2f}%\n\n")
    f.write(classification_report(all_labels, all_preds,
                                  target_names=DISPLAY_NAMES,
                                  zero_division=0))
print(f"  📄  Results text      → {results_path}\n")
