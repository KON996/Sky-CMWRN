import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from cbam_attention import CBAMBlock


class MobileNetV3CBAMWeatherClassifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, reduction=16):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.base = mobilenet_v3_small(weights=weights)
        feature_dim = self.base.classifier[0].in_features
        self.attention = CBAMBlock(channels=feature_dim, reduction=reduction, kernel_size=7)
        self.base.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.1, inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.base.features(x)
        x = self.attention(x)
        x = self.base.avgpool(x)
        x = x.flatten(1)
        return self.base.classifier(x)


def get_model(pretrained=True, num_classes=3):
    return MobileNetV3CBAMWeatherClassifier(num_classes=num_classes, pretrained=pretrained)
