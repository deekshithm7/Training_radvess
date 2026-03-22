# preprocessing/extract_audio.py
# ============================================================
#  STEP 3 — Extract AUDIO features using WavLM-Base+
#
#  Input  : data/raw/Actor_01/ … Actor_24/  (*.wav)
#  Output : data/processed/audio_embeddings/<stem>.npy
#           Shape: [T_a, 768]  (WavLM-Base+ hidden size = 768)
#
#  Downloads: ~360 MB on first run
#  Time: ~20–40 min for all 1440 files on CPU; much faster on GPU
#  Run:  python preprocessing\extract_audio.py
# ============================================================

import os
import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, AutoModel
from tqdm import tqdm

RAW_DIR    = "data/raw"
OUTPUT_DIR = "data/processed/audio_embeddings"
TARGET_SR  = 16000   # WavLM requires 16 kHz

# ── Load model ────────────────────────────────────────────────
print("\n  Loading WavLM-Base+ (downloads ~360 MB first time) …")
processor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
wavlm     = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
wavlm.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
wavlm  = wavlm.to(device)
print(f"  Device: {device}\n")


# ── Helpers ───────────────────────────────────────────────────

def load_audio(wav_path: str) -> torch.Tensor:
    """Load .wav → 1-D float32 tensor at 16 kHz."""
    waveform, sr = torchaudio.load(wav_path)
    if waveform.shape[0] > 1:                              # stereo → mono
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
    return waveform.squeeze(0)   # [T]


def embed_audio(wav_path: str):
    """wav_path → numpy array [T_a, 768], or None on error."""
    try:
        waveform = load_audio(wav_path)
    except Exception as e:
        print(f"\n  ⚠️  Load error {wav_path}: {e}")
        return None

    inputs = processor(
        waveform.numpy(),
        sampling_rate=TARGET_SR,
        return_tensors="pt"
    )
    input_values = inputs.input_values.to(device)   # [1, T]

    with torch.no_grad():
        out    = wavlm(input_values)
        hidden = out.last_hidden_state.squeeze(0)   # [T_a, 768]

    return hidden.cpu().numpy()


# ── Main ──────────────────────────────────────────────────────

def extract_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved = skipped = failed = 0

    # Collect all wav paths across Actor_01 … Actor_24
    wav_paths = []
    for actor_num in range(1, 25):
        actor_dir = os.path.join(RAW_DIR, f"Actor_{actor_num:02d}")
        if not os.path.exists(actor_dir):
            print(f"  ⚠️  Not found: {actor_dir} — skipping")
            continue
        for fname in os.listdir(actor_dir):
            if fname.endswith(".wav") and not fname.startswith("._"):
                stem = os.path.splitext(fname)[0]
                wav_paths.append((stem, os.path.join(actor_dir, fname)))

    print(f"  Found {len(wav_paths)} WAV files across 24 actors\n")

    for stem, wav_path in tqdm(wav_paths, desc="  Extracting audio"):
        save_path = os.path.join(OUTPUT_DIR, f"{stem}.npy")
        if os.path.exists(save_path):
            skipped += 1
            continue

        emb = embed_audio(wav_path)
        if emb is not None:
            np.save(save_path, emb)   # shape [T_a, 768]
            saved += 1
        else:
            failed += 1

    print(f"\n  ✅  Audio done: {saved} saved  |  {skipped} existed  |  {failed} failed")
    print(f"      → {OUTPUT_DIR}")
    print("\n  Run next:")
    print("      python train.py\n")


if __name__ == "__main__":
    extract_all()
