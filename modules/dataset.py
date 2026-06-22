import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from .preprocessing import extract_frames, extract_audio_mel
from .transforms import get_image_transforms, get_video_transforms

class MultimodalDeepfakeDataset(Dataset):
    """
    A unified dataset capable of handling images, videos, and audio.
    Supports lazy loading to prevent RAM exhaustion on 100GB+ datasets.
    """
    def __init__(self, data_dir, config, split='train'):
        """
        Args:
            data_dir: Path to the root directory containing 'real' and 'fake' subfolders (or Audio/Image/Video folders containing them)
            config: The loaded configuration dictionary
            split: 'train', 'val', or 'test'
        """
        self.config = config['data']
        self.is_train = (split == 'train')
        self.split = split
        
        # Scan directory and split files
        self.data = self._scan_directory(data_dir, split)
        
        if len(self.data) == 0:
            print(f"Warning: No valid media files found in {data_dir} for split {split}.")


        
        # Setup transforms
        self.image_transform = get_image_transforms(self.config['image_size'], self.is_train)
        self.video_transform = get_video_transforms(self.config['image_size'], self.is_train)

    def _scan_directory(self, root_dir, split):
        """Scans the root directory, sorts for determinism, and splits the dataset."""
        data_list = []
        root_path = Path(root_dir)
        
        if not root_path.exists():
            return pd.DataFrame(columns=['file_path', 'label', 'modality'])
            
        IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
        
        real_keywords = ['real', 'authentic', 'original', '0']
        
        # Find all valid files
        all_files = []
        for file_path in root_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS):
                all_files.append(file_path)
                
        # Sort files deterministically so splits are always exactly the same
        all_files.sort()
        
        # Split into train/val/test (80/10/10)
        total = len(all_files)
        train_end = int(total * 0.8)
        val_end = train_end + int(total * 0.1)
        
        if split == 'train':
            split_files = all_files[:train_end]
        elif split == 'val':
            split_files = all_files[train_end:val_end]
        else:
            split_files = all_files[val_end:]
            
        for file_path in split_files:
            ext = file_path.suffix.lower()
            
            modality = None
            if ext in IMAGE_EXTS: modality = 'image'
            elif ext in VIDEO_EXTS: modality = 'video'
            elif ext in AUDIO_EXTS: modality = 'audio'
            
            parts = [p.lower() for p in file_path.parts]
            is_real = any(kw in parts for kw in real_keywords)
            label = 0 if is_real else 1
            
            data_list.append({
                'file_path': str(file_path),
                'label': label,
                'modality': modality
            })
                    
        return pd.DataFrame(data_list)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        file_path = row['file_path']
        label = int(row['label']) # 0 for Real, 1 for Fake
        modality = row['modality'].lower() # 'video', 'image', or 'audio'
        
        # Initialize empty tensors for all modalities
        # The fusion model expects inputs from all 3, so we pad what's missing
        image_tensor = torch.zeros((3, self.config['image_size'], self.config['image_size']))
        video_tensor = torch.zeros((self.config['max_video_frames'], 3, self.config['image_size'], self.config['image_size']))
        audio_tensor = torch.zeros((1, self.config['n_mels'], int(self.config['audio_sample_rate'] * self.config['audio_duration'] / 512) + 1))
        
        try:
            if modality == 'video':
                # 1. Extract frames for video model
                frames = extract_frames(file_path, self.config['max_video_frames'])
                transformed_frames = []
                for frame in frames:
                    transformed = self.video_transform(image=frame)['image']
                    transformed_frames.append(transformed)
                video_tensor = torch.stack(transformed_frames) # Shape: (T, C, H, W)
                
                # 2. Extract a single representative frame for image model (e.g., middle frame)
                mid_idx = len(frames) // 2
                image_tensor = self.image_transform(image=frames[mid_idx])['image']
                
                # 3. Extract audio mel-spectrogram
                audio_tensor = extract_audio_mel(
                    file_path, 
                    sample_rate=self.config['audio_sample_rate'],
                    duration=self.config['audio_duration'],
                    n_mels=self.config['n_mels']
                )
                
            elif modality == 'image':
                # Load image
                img = cv2.imread(file_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                image_tensor = self.image_transform(image=img)['image']
                
            elif modality == 'audio':
                # Load audio
                audio_tensor = extract_audio_mel(
                    file_path, 
                    sample_rate=self.config['audio_sample_rate'],
                    duration=self.config['audio_duration'],
                    n_mels=self.config['n_mels']
                )
                
        except Exception as e:
            # If a file is corrupted, return zero tensors to keep training going
            # In a production environment, logging the corrupted file path is crucial
            pass
            
        return {
            'image': image_tensor,
            'video': video_tensor,
            'audio': audio_tensor,
            'label': torch.tensor(label, dtype=torch.float32)
        }
