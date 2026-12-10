
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Encoder(nn.Module):

    def __init__(self, num_classes=8, pretrained=True):

        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = resnet18(weights=weights)

        # Original ResNet-18 feature dimension is 512
        self.backbone.fc = nn.Identity()

        # Classification head for our 8 action classes
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_features=False):

        # Extract 512-dimensional visual features
        features = self.backbone(x)

        # Predict one of the eight action classes
        logits = self.classifier(features)

        if return_features:
            return logits, features

        return logits

    def extract_features(self, x):

        with torch.no_grad():
            features = self.backbone(x)

        return features
