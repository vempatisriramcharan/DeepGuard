import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class VideoModel(nn.Module):
    def __init__(self, hidden_dim=256, pretrained=True, rnn_hidden_size=128, rnn_layers=1):
        super(VideoModel, self).__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        
        # Replace classifier to get spatial features
        self.feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
        # Temporal aggregation using GRU
        self.rnn = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(rnn_hidden_size * 2, hidden_dim), # * 2 for bidirectional
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        # x shape: (batch_size, num_frames, C, H, W)
        b, t, c, h, w = x.shape
        
        # Flatten batch and time dimensions
        x = x.view(b * t, c, h, w)
        
        # Get spatial features
        spatial_features = self.backbone(x) # (b*t, feature_dim)
        
        # Reshape for RNN
        spatial_features = spatial_features.view(b, t, -1) # (b, t, feature_dim)
        
        # Pass through RNN
        rnn_out, hidden = self.rnn(spatial_features) # rnn_out: (b, t, rnn_hidden_size*2)
        
        # Take the output of the last time step
        last_out = rnn_out[:, -1, :] # (b, rnn_hidden_size*2)
        
        embeddings = self.fc(last_out) # (b, hidden_dim)
        return embeddings
