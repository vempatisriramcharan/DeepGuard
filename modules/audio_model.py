import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class AudioModel(nn.Module):
    def __init__(self, hidden_dim=256, pretrained=True):
        super(AudioModel, self).__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        
        # Modify first conv layer to accept 1 channel (Mel Spectrogram) instead of 3
        original_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # If pretrained, sum the weights across the RGB channels to initialize the 1-channel conv
        if pretrained:
            with torch.no_grad():
                self.backbone.conv1.weight.copy_(original_conv1.weight.sum(dim=1, keepdim=True))
                
        # Replace classifier
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        self.fc = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        # x is (batch, 1, n_mels, time)
        features = self.backbone(x)
        embeddings = self.fc(features)
        return embeddings
