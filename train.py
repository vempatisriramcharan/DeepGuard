import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from modules.dataset import MultimodalDeepfakeDataset
from modules.fusion_model import MultimodalFusionModel
from utils.logger import setup_logger
from utils.metrics import compute_metrics

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, accumulation_steps, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc="Training")
    for i, batch in enumerate(pbar):
        images = batch['image'].to(device, non_blocking=True)
        videos = batch['video'].to(device, non_blocking=True)
        audios = batch['audio'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True).unsqueeze(1)
        
        # Mixed Precision Forward pass
        with torch.amp.autocast('cuda'):
            logits = model(images, audios, videos)
            loss = criterion(logits, labels)
            
            # Normalize loss for gradient accumulation
            loss = loss / accumulation_steps
            
        # Mixed Precision Backward pass
        scaler.scale(loss).backward()
        
        # Update weights every 'accumulation_steps'
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(dataloader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        running_loss += loss.item() * accumulation_steps
        
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        preds = (probs > 0.5).astype(int)
        
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': running_loss / (i + 1)})
        
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return running_loss / len(dataloader), metrics

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            images = batch['image'].to(device, non_blocking=True)
            videos = batch['video'].to(device, non_blocking=True)
            audios = batch['audio'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True).unsqueeze(1)
            
            with torch.amp.autocast('cuda'):
                logits = model(images, audios, videos)
                loss = criterion(logits, labels)
                
            running_loss += loss.item()
            
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return running_loss / len(dataloader), metrics

def main():
    logger = setup_logger("training", config.LOGS_DIR)
    
    device = torch.device(config.DEVICE)
    logger.info(f"Using device: {device}")
    
    # Check if directory exists, if not, print warning and exit
    if not os.path.exists(config.DATASET_ROOT_DIR):
        logger.error(f"Root dataset directory not found: {config.DATASET_ROOT_DIR}. Please update config.py.")
        return
        
    # Datasets and DataLoaders
    # Note: dataset will use config directly internally
    train_dataset = MultimodalDeepfakeDataset(config.DATASET_ROOT_DIR, config, split='train')
    val_dataset = MultimodalDeepfakeDataset(config.DATASET_ROOT_DIR, config, split='val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    # Model
    model = MultimodalFusionModel(hidden_dim=config.FUSION_HIDDEN_DIM).to(device)
    
    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=float(config.LEARNING_RATE),
        weight_decay=float(config.WEIGHT_DECAY)
    )
    
    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda', enabled=config.MIXED_PRECISION)
    
    # Training Loop
    start_epoch = 0
    best_val_auc = 0.0
    patience_counter = 0
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    
    latest_checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, "latest_fusion_model.pth")
    best_checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, "best_fusion_model.pth")
    
    resume_path = latest_checkpoint_path if os.path.exists(latest_checkpoint_path) else (best_checkpoint_path if os.path.exists(best_checkpoint_path) else None)
    
    if resume_path:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_auc = checkpoint.get('val_auc', 0.0)
        logger.info(f"Resumed at epoch {start_epoch} with best_val_auc {best_val_auc:.4f}")
    
    epochs = config.NUM_EPOCHS
    accumulation_steps = config.GRADIENT_ACCUMULATION_STEPS
    
    for epoch in range(start_epoch, epochs):
        logger.info(f"Epoch [{epoch+1}/{epochs}]")
        
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, accumulation_steps, device
        )
        
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        logger.info(f"Train - Loss: {train_loss:.4f}, AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        logger.info(f"Val   - Loss: {val_loss:.4f}, AUC: {val_metrics['auc']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        # Save latest model for resuming
        latest_path = os.path.join(config.CHECKPOINTS_DIR, "latest_fusion_model.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_auc': best_val_auc
        }, latest_path)
        
        # Save Best Model
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            patience_counter = 0
            checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, "best_fusion_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': best_val_auc
            }, checkpoint_path)
            logger.info(f"Saved new best model to {checkpoint_path}")
        else:
            patience_counter += 1
            
        # Early Stopping
        if patience_counter >= config.PATIENCE:
            logger.info("Early stopping triggered.")
            break

if __name__ == "__main__":
    main()
