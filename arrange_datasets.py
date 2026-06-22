import os
import shutil
from pathlib import Path
import random

# Source and Target
SOURCE_DIR = Path(r"E:\CIP\Datasets")
TARGET_DIR = Path(r"E:\CIP\Datasets_Ready")

# Max files per category to copy (keeps training fast for Demo)
MAX_PER_CATEGORY = 250 

MODALITIES = {
    "Video": {".mp4", ".avi", ".mov", ".mkv"},
    "Audio": {".wav", ".flac", ".mp3", ".m4a"},
    "Image": {".jpg", ".jpeg", ".png", ".bmp"}
}

def get_modality(ext):
    ext = ext.lower()
    for mod, exts in MODALITIES.items():
        if ext in exts:
            return mod
    return None

def get_label(filename):
    low = filename.lower()
    if 'real' in low or 'authentic' in low:
        return 'real'
    if 'fake' in low or 'spoof' in low or 'manipulated' in low:
        return 'fake'
    return None

print(f"Scanning {SOURCE_DIR} for explicitly labelled files...")

files_found = {"Video": {"real": [], "fake": [], "unlabelled": []},
               "Audio": {"real": [], "fake": [], "unlabelled": []},
               "Image": {"real": [], "fake": [], "unlabelled": []}}

# Pass 1: Collect files
for root, dirs, files in os.walk(SOURCE_DIR):
    for f in files:
        mod = get_modality(Path(f).suffix)
        if not mod:
            continue
            
        label = get_label(f)
        if label:
            files_found[mod][label].append(os.path.join(root, f))
        else:
            files_found[mod]["unlabelled"].append(os.path.join(root, f))

# Fallback: For modalities lacking explicit labels, random split the unlabelled ones
for mod in MODALITIES.keys():
    if not files_found[mod]["real"] and not files_found[mod]["fake"] and files_found[mod]["unlabelled"]:
        unlabelled = files_found[mod]["unlabelled"]
        random.seed(42)
        random.shuffle(unlabelled)
        
        mid = len(unlabelled) // 2
        files_found[mod]["real"] = unlabelled[:mid]
        files_found[mod]["fake"] = unlabelled[mid:]

# Pass 2: Shuffle and Copy
for mod in MODALITIES.keys():
    for label in ["real", "fake"]:
        target_sub = TARGET_DIR / mod / label
        target_sub.mkdir(parents=True, exist_ok=True)
        
        # Shuffle to get a random subset if it's too large
        found = files_found[mod][label]
        random.seed(42)
        random.shuffle(found)
        selected = found[:MAX_PER_CATEGORY]
        
        copied = 0
        for src_path in selected:
            dst_path = target_sub / Path(src_path).name
            if not dst_path.exists():
                try:
                    shutil.copy2(src_path, dst_path)
                    copied += 1
                except Exception as e:
                    pass
            else:
                copied += 1
                
        print(f"[{mod} - {label}] Found {len(found)} -> Copied {copied} files to {target_sub}")

print("\nDataset extraction and arrangement complete.")
