import torch.nn as nn
from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

from cbam_attention import CBAMBlock


class EfficientNetV2CBAMWeatherClassifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, reduction=16):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        self.base = efficientnet_v2_s(weights=weights)
        feature_dim = self.base.classifier[1].in_features
        self.attention = CBAMBlock(channels=feature_dim, reduction=reduction, kernel_size=7)
        self.base.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.base.features(x)
        x = self.attention(x)
        x = self.base.avgpool(x)
        x = x.flatten(1)
        return self.base.classifier(x)


def get_model(pretrained=True, num_classes=3):
    return EfficientNetV2CBAMWeatherClassifier(num_classes=num_classes, pretrained=pretrained)
