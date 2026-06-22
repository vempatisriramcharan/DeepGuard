"""
DeepGuard / Sach-AI — Central Configuration File
Modify the DATASET paths below to match your local setup.
All other settings can be tuned here without touching module code.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# PROJECT ROOT
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

# ─────────────────────────────────────────────
# DATASET PATHS  ← EDIT THESE
# ─────────────────────────────────────────────
DATASET_ROOT_DIR  = Path(r"E:\CIP\Datasets_Ready")

# Specific Modality Folders
DATASET_AUDIO_DIR = DATASET_ROOT_DIR / "Audio"
DATASET_IMAGE_DIR = DATASET_ROOT_DIR / "Image"
DATASET_VIDEO_DIR = DATASET_ROOT_DIR / "Video"

# Expected subdirectory layout inside each dataset folder:
#   Audio/
#     real/   ← genuine audio files (.wav / .flac / .mp3)
#     fake/   ← spoofed audio files
#   Image/
#     real/   ← genuine face images (.jpg / .png)
#     fake/   ← GAN-generated / manipulated images
#   Video/
#     real/   ← genuine video files (.mp4 / .avi)
#     fake/   ← deepfake video files

# ─────────────────────────────────────────────
# OUTPUT / CHECKPOINT PATHS
# ─────────────────────────────────────────────
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR     = PROJECT_ROOT / "outputs"
LOGS_DIR        = PROJECT_ROOT / "logs"

for _d in [CHECKPOINTS_DIR, OUTPUTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
IMAGE_SIZE      = 224          # Resize target (H x W)
FACE_MARGIN     = 20           # Pixels to add around detected face bbox
AUDIO_SR        = 16000        # Target sample rate (Hz)
AUDIO_DURATION  = 3            # Seconds per audio window
AUDIO_HOP       = 1            # Hop between windows (seconds)
N_MELS          = 128          # Mel spectrogram bins
VIDEO_MAX_FRAMES= 8           # Frames sampled per video clip

# ─────────────────────────────────────────────
# MODEL HYPERPARAMETERS
# ─────────────────────────────────────────────
# Fusion Model setup
FUSION_HIDDEN_DIM   = 256
IMAGE_BACKBONE      = "efficientnet_b0"
AUDIO_BACKBONE      = "resnet18"
VIDEO_BACKBONE      = "efficientnet_b0"

# ─────────────────────────────────────────────
# FUSION WEIGHTS  (No longer needed for inference as the neural network handles it, kept for backward compatibility if needed)
# ─────────────────────────────────────────────
FUSION_WEIGHT_VIDEO = 0.33
FUSION_WEIGHT_AUDIO = 0.33
FUSION_WEIGHT_IMAGE = 0.34

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
BATCH_SIZE      = 4            # Reduced to fit 6GB VRAM
GRADIENT_ACCUMULATION_STEPS = 8 # Effective batch size = 32
MIXED_PRECISION = True         # FP16 training
NUM_EPOCHS      = 20
LEARNING_RATE   = 1e-4
WEIGHT_DECAY    = 1e-5
VAL_SPLIT       = 0.1          # Split handled dynamically
NUM_WORKERS     = 4
PATIENCE        = 5

# ─────────────────────────────────────────────
# INFERENCE THRESHOLD
# ─────────────────────────────────────────────
DETECTION_THRESHOLD = 0.5      # P(fake) > threshold → DEEPFAKE

# ─────────────────────────────────────────────
# API / UI
# ─────────────────────────────────────────────
API_HOST  = "127.0.0.1"
API_PORT  = 8000
UI_PORT   = 8502
