"""
Inference Engine for DeepGuard / Sach-AI
Loads the unified Multimodal Fusion Model and runs end-to-end prediction
on a single video, audio, or image file.
"""

import torch
from pathlib import Path
from typing import Optional
import os
import hashlib
from utils.tictoc import TicToc

import config
from modules.fusion_model import MultimodalFusionModel
from modules.dataset import extract_frames, extract_audio_mel
from modules.transforms import get_image_transforms, get_video_transforms

# Supported extensions per modality
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

class ModalityScore:
    def __init__(self, score):
        self.score = score

class FusionResult:
    def __init__(self, verdict, confidence_pct, video_score=None, audio_score=None, image_score=None, 
                 start_time=None, end_time=None, audio_sig=None, model_data=None, gist=None):
        self.verdict = verdict
        self.confidence_pct = confidence_pct
        self.video = ModalityScore(video_score)
        self.audio = ModalityScore(audio_score)
        self.image = ModalityScore(image_score)
        self.start_time = start_time
        self.end_time = end_time
        self.audio_sig = audio_sig
        self.model_data = model_data
        self.gist = gist
        
    def to_dict(self):
        return {
            "verdict": self.verdict,
            "confidence_pct": self.confidence_pct,
            "video_score": self.video.score,
            "audio_score": self.audio.score,
            "image_score": self.image.score,
            "metrics": {
                "start_time": self.start_time,
                "end_time": self.end_time
            },
            "audio_signature": self.audio_sig,
            "model_data": self.model_data,
            "gist": self.gist
        }

class DeepGuardInference:
    """
    Wraps the unified Multimodal Fusion Model.
    Call `.predict(file_path)` for any supported media file.
    """

    def __init__(self, load_pretrained_weights: bool = True):
        self.device = config.DEVICE
        print(f"\n[DeepGuard] Initialising unified model on device: {self.device}")

        # Instantiate unified model
        self.model = MultimodalFusionModel(hidden_dim=config.FUSION_HIDDEN_DIM).to(self.device)

        # Attempt to load fine-tuned checkpoint
        checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, "best_fusion_model.pth")
        if load_pretrained_weights and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"[DeepGuard] Loaded checkpoint from {checkpoint_path}")
        else:
            print("[WARNING] No trained checkpoint found. Model is using random weights.")

        self.model.eval()
        print("[DeepGuard] Unified Model ready.\n")

    def predict(self, file_path: str) -> FusionResult:
        """
        Detect deepfake in a given file.
        The modality is inferred from the file extension.
        Returns a FusionResult with timing and signatures.
        """
        timer = TicToc()
        timer.tic()
        
        p   = Path(file_path)
        ext = p.suffix.lower()

        modality = None
        if ext in VIDEO_EXTS: modality = 'video'
        elif ext in AUDIO_EXTS: modality = 'audio'
        elif ext in IMAGE_EXTS: modality = 'image'
        else:
            print(f"[WARNING] Unsupported file extension: {ext}")
            timer.toc()
            return FusionResult("UNKNOWN", 0.0)

        image_transform = get_image_transforms(config.IMAGE_SIZE, is_train=False)
        video_transform = get_video_transforms(config.IMAGE_SIZE, is_train=False)
        
        # Initialize empty tensors
        image_tensor = torch.zeros((1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)).to(self.device)
        video_tensor = torch.zeros((1, config.VIDEO_MAX_FRAMES, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)).to(self.device)
        audio_tensor = torch.zeros((1, 1, config.N_MELS, int(config.AUDIO_SR * config.AUDIO_DURATION / 512) + 1)).to(self.device)
        
        audio_sig = "N/A"
        
        with torch.no_grad():
            if modality == 'video':
                print(f"[Inference] Running unified VIDEO detection on: {p.name}")
                frames = extract_frames(file_path, config.VIDEO_MAX_FRAMES)
                transformed_frames = [video_transform(image=f)['image'] for f in frames]
                if transformed_frames:
                    video_tensor[0] = torch.stack(transformed_frames)
                    mid_idx = len(frames) // 2
                    image_tensor[0] = image_transform(image=frames[mid_idx])['image']
                try:
                    audio_mel = extract_audio_mel(file_path, config.AUDIO_SR, config.AUDIO_DURATION, config.N_MELS)
                    audio_tensor[0] = audio_mel
                    audio_sig = hashlib.sha256(audio_mel.cpu().numpy().tobytes()).hexdigest()[:16]
                except:
                    pass 
                
            elif modality == 'image':
                print(f"[Inference] Running unified IMAGE detection on: {p.name}")
                import cv2
                img = cv2.imread(file_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    image_tensor[0] = image_transform(image=img)['image']
                
            elif modality == 'audio':
                print(f"[Inference] Running unified AUDIO detection on: {p.name}")
                try:
                    audio_mel = extract_audio_mel(file_path, config.AUDIO_SR, config.AUDIO_DURATION, config.N_MELS)
                    audio_tensor[0] = audio_mel
                    audio_sig = hashlib.sha256(audio_mel.cpu().numpy().tobytes()).hexdigest()[:16]
                except:
                    pass
                
            # Mixed precision inference
            with torch.amp.autocast('cuda'):
                logits = self.model(image_tensor, audio_tensor, video_tensor)
                prob = torch.sigmoid(logits).item()
                
        timer.toc()
        start, end = timer.get_times()
        
        prediction = "DEEPFAKE" if prob >= config.DETECTION_THRESHOLD else "AUTHENTIC"
        confidence_pct = prob * 100
        
        # Populate modality scores
        vid_score = prob if modality == 'video' else None
        aud_score = prob if modality == 'audio' or modality == 'video' else None
        img_score = prob if modality == 'image' or modality == 'video' else None
        
        model_data = {
            "raw_probability": prob,
            "modality": modality,
            "device": self.device
        }
        
        gist = f"Media '{p.name}' analysed as {prediction} ({confidence_pct:.1f}% confidence) via {modality} branch."
        
        return FusionResult(
            prediction, confidence_pct, vid_score, aud_score, img_score,
            start_time=start, end_time=end, audio_sig=audio_sig,
            model_data=model_data, gist=gist
        )
