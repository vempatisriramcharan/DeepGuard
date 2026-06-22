import torch
import torch.nn as nn
from .image_model import ImageModel
from .audio_model import AudioModel
from .video_model import VideoModel

class MultimodalFusionModel(nn.Module):
    def __init__(self, hidden_dim=256):
        super(MultimodalFusionModel, self).__init__()
        
        # Modality specific branches
        self.image_model = ImageModel(hidden_dim=hidden_dim)
        self.audio_model = AudioModel(hidden_dim=hidden_dim)
        self.video_model = VideoModel(hidden_dim=hidden_dim)
        
        # Fusion Layer
        self.fusion_fc = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, 1) # Binary classification output (logits)
        )

    def forward(self, x_img, x_audio, x_video):
        """
        x_img: (B, C, H, W)
        x_audio: (B, 1, n_mels, time)
        x_video: (B, T, C, H, W)
        """
        img_emb = self.image_model(x_img)
        audio_emb = self.audio_model(x_audio)
        video_emb = self.video_model(x_video)
        
        # Concatenate embeddings
        fused_features = torch.cat((img_emb, audio_emb, video_emb), dim=1) # (B, hidden_dim * 3)
        
        logits = self.fusion_fc(fused_features)
        
        return logits
