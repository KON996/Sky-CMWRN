import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class MobileNetV3SkyClassifier(nn.Module):
    def __init__(self, pretrained=True):
        """
        MobileNetV3-Small 天空分类模型（有天空/无天空）

        参数:
            pretrained (bool): 是否使用预训练权重 (默认: True)
            freeze_base (bool): 是否冻结基础网络权重 (默认: True)
        """
        super().__init__()

        # 加载预训练的MobileNetV3-Small
        if pretrained:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            self.base = mobilenet_v3_small(weights=weights)
            print("加载了MobileNetV3-Small预训练权重 (ImageNet)")
        else:
            self.base = mobilenet_v3_small()
            print("使用随机初始化的MobileNetV3-Small权重")


        # 修改分类头为二分类输出
        # 获取分类头的输入特征维度
        num_ftrs = self.base.classifier[0].in_features

        # 创建新的分类头部（天空二分类）
        self.base.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 256),  # 中间层
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.1, inplace=True),
            nn.Linear(256, 2)  # 二分类输出（有天空/无天空）
        )

        # 确保分类头可训练
        for param in self.base.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.base(x)

def get_mobile_model():
    """
    创建并返回MobileNetV3天空分类模型实例
    输入尺寸要求：224x224 RGB图像（MobileNetV3默认尺寸）
    """
    # 使用预训练权重并冻结基础网络
    model = MobileNetV3SkyClassifier(pretrained=True)
    return model
