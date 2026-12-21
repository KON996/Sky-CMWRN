import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class EfficientNetV2SkyClassifier(nn.Module):
    def __init__(self, pretrained=True, freeze_base=False):
        """
        EfficientNetV2-S 天空分类模型（有天空/无天空）

        参数:
            pretrained (bool): 是否使用预训练权重 (默认: True)
            freeze_base (bool): 是否冻结基础网络权重 (默认: True)
        """
        super().__init__()

        # 加载预训练的EfficientNetV2-S
        if pretrained:
            weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
            self.base = efficientnet_v2_s(weights=weights)
            print("加载了EfficientNetV2-S预训练权重 (ImageNet)")
        else:
            self.base = efficientnet_v2_s()
            print("使用随机初始化的EfficientNetV2-S权重")

        # 冻结基础网络权重（迁移学习）
        if freeze_base:
            for param in self.base.parameters():
                param.requires_grad = False
            print("冻结了基础网络权重")

        # 修改分类头为二分类输出
        num_ftrs = self.base.classifier[1].in_features

        # 创建新的分类头部（天空二分类）
        self.base.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(num_ftrs, 128),  # 中间层
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(128, 2)  # 二分类输出（有天空/无天空）
        )

        # 确保分类头可训练
        for param in self.base.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.base(x)

def get_efficient_model():
    """
    创建并返回EfficientNetV2天空分类模型实例
    输入尺寸要求：384x384 RGB图像（EfficientNetV2-S默认尺寸）
    """
    # 使用预训练权重并冻结基础网络
    model = EfficientNetV2SkyClassifier(pretrained=True)
    return model



