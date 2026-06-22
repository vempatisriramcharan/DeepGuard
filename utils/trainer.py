"""
Training utilities for DeepGuard / Sach-AI.
Provides a single `train_model` function used by all three branch trainers.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader:   DataLoader,
                model_name:   str,
                num_epochs:   int  = config.NUM_EPOCHS,
                lr:           float = config.LEARNING_RATE,
                weight_decay: float = config.WEIGHT_DECAY,
                save_best:    bool  = True) -> nn.Module:
    """
    Generic training loop with:
      • BCE loss (binary classification)
      • Adam optimiser
      • ReduceLROnPlateau scheduler
      • Best-model checkpoint saving

    Returns the trained model (best weights if save_best=True).
    """
    device     = config.DEVICE
    model      = model.to(device)
    criterion  = nn.BCELoss()
    optimiser  = torch.optim.Adam(model.parameters(),
                                  lr=lr, weight_decay=weight_decay)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", patience=3, factor=0.5
    )

    ckpt_path  = config.CHECKPOINTS_DIR / f"{model_name}_best.pt"
    best_val_loss = float("inf")

    print(f"\n{'='*60}")
    print(f"  Training: {model_name}  |  Device: {device}")
    print(f"  Epochs: {num_epochs}  |  LR: {lr}  |  Batch: {config.BATCH_SIZE}")
    print(f"{'='*60}")

    for epoch in range(1, num_epochs + 1):
        # ── Training phase ────────────────────────────────────────────────
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        t0 = time.time()

        for batch_x, batch_y in train_loader:
            if batch_x is None:          # safe_collate returned empty batch
                continue
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).unsqueeze(1)  # (B, 1)

            optimiser.zero_grad()
            preds = model(batch_x)                     # (B, 1)
            loss  = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()

            train_loss    += loss.item() * len(batch_y)
            predicted      = (preds >= 0.5).float()
            train_correct += (predicted == batch_y).sum().item()
            train_total   += len(batch_y)

        avg_train_loss = train_loss / max(train_total, 1)
        train_acc      = train_correct / max(train_total, 1)

        # ── Validation phase ──────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                if batch_x is None:      # safe_collate returned empty batch
                    continue
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device).unsqueeze(1)
                preds   = model(batch_x)
                loss    = criterion(preds, batch_y)

                val_loss    += loss.item() * len(batch_y)
                predicted    = (preds >= 0.5).float()
                val_correct += (predicted == batch_y).sum().item()
                val_total   += len(batch_y)

        avg_val_loss = val_loss / max(val_total, 1)
        val_acc      = val_correct / max(val_total, 1)
        scheduler.step(avg_val_loss)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{num_epochs}]  "
              f"Train Loss: {avg_train_loss:.4f}  Acc: {train_acc:.4f}  |  "
              f"Val Loss: {avg_val_loss:.4f}  Acc: {val_acc:.4f}  "
              f"({elapsed:.1f}s)")

        # -- Save best checkpoint ------------------------------------------
        if save_best and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), ckpt_path)
            print(f"  [SUCCESS] Best model saved -> {ckpt_path}")

    # Load best weights before returning
    if save_best and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"\nLoaded best weights from: {ckpt_path}")

    return model


def load_checkpoint(model: nn.Module, model_name: str) -> bool:
    """
    Load saved weights into model in-place.
    Returns True on success, False if checkpoint not found.
    """
    ckpt_path = config.CHECKPOINTS_DIR / f"{model_name}_best.pt"
    if not ckpt_path.exists():
        print(f"[INFO] No checkpoint found at: {ckpt_path}")
        return False
    model.load_state_dict(
        torch.load(ckpt_path, map_location=config.DEVICE, weights_only=True)
    )
    model.eval()
    print(f"[INFO] Loaded checkpoint: {ckpt_path}")
    return True
