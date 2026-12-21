import torch
import torch.nn as nn
import torchvision.models as models
import copy


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.relu = nn.ReLU()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        B, C, H, W = x.size()
        x_h = self.pool_h(x)                     # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2) # (B, C, 1, W) -> (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.relu(y)

        x_h, x_w = torch.split(y, [H, W], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # (B, d, W, 1) -> (B, d, 1, W)

        a_h = self.conv_h(x_h).sigmoid()  # (B, C, H, 1)
        a_w = self.conv_w(x_w).sigmoid()  # (B, C, 1, W)

        out = identity * a_w * a_h

        return out


# ECA模块
class ECAAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size,
                              padding=(kernel_size - 1) // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.gap(x)  # (B, C, 1, 1)
        y = y.squeeze(-1).permute(0, 2, 1)   # (B, 1, C)
        y = self.conv(y)                     # (B, 1, C)
        y = self.sigmoid(y)                  # (B, 1, C)
        y = y.permute(0, 2, 1).unsqueeze(-1) # (B, C, 1, 1)
        return x * y.expand_as(x)


def _get_last_conv_out_channels(module: nn.Module) -> int:
    """
    从给定的 module 中找到最后一个 nn.Conv2d 的 out_channels。
    用于获取 MobileNetV3-small 最终的特征维度。
    """
    last_out_channels = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last_out_channels = m.out_channels
    if last_out_channels is None:
        raise ValueError("No Conv2d found in module when trying to infer channels.")
    return last_out_channels


class WeatherMobileNetV3(nn.Module):
    def __init__(self,
                 pretrained: bool = True,
                 num_unshared_blocks: int = 1):
        """
        :param pretrained: 是否加载 ImageNet 预训练权重
        :param num_unshared_blocks: 每个任务独享的最后多少个卷积块
               例如:
                 1 => 除最后 1 个卷积块外其余共享（你原来的做法）
                 2 => 除最后 2 个卷积块外其余共享
                 ...
        """
        super(WeatherMobileNetV3, self).__init__()

        # 加载预训练 MobileNetV3-small
        # 如果你用的是较新的 torchvision，可以用 weights 参数：
        # mobilenet = models.mobilenet_v3_small(
        #     weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        # )
        # mobilenet = models.mobilenet_v3_small(pretrained=pretrained)
        #
        # features = list(mobilenet.features.children())
        # total_blocks = len(features)
        # # print(total_blocks)
        # # 加载预训练 MobileNetV3-small
        if pretrained:
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            mobilenet = models.mobilenet_v3_small(weights=weights)
        else:
            mobilenet = models.mobilenet_v3_small(weights=None)

        features = list(mobilenet.features.children())
        total_blocks = len(features)
        print(total_blocks)
        if num_unshared_blocks < 0 or num_unshared_blocks > total_blocks:
            raise ValueError(
                f"num_unshared_blocks 必须在 [0, {total_blocks}] 之间, "
                f"但当前为 {num_unshared_blocks}"
            )

        # 共享层：前 total_blocks - num_unshared_blocks 个
        shared_end = total_blocks - num_unshared_blocks
        self.shared_layers = nn.Sequential(*features[:shared_end])

        # 任务特定层：最后 num_unshared_blocks 个（复制两份给两个任务）
        if num_unshared_blocks > 0:
            task_specific = nn.Sequential(*features[shared_end:])
        else:
            # 所有层都共享的情况（如果你以后想试试 num_unshared_blocks=0）
            task_specific = nn.Identity()

        self.sunny_block = copy.deepcopy(task_specific)  # 阴晴回归分支
        self.rain_block = copy.deepcopy(task_specific)   # 降雨分类分支

        # 获取最终特征维度（MobileNetV3-small 的最后输出通道）
        self.feature_dim = _get_last_conv_out_channels(mobilenet.features)

        # 注意力模块：作用在两个任务的最后特征图上
        self.Cor_attention = CoordAtt(self.feature_dim, self.feature_dim)
        self.ECA_attention = ECAAttention()

        # 共享自适应平均池化层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 任务特定头部
        self._build_task_heads()

    def _build_task_heads(self):
        """为两个任务分别构建头部"""
        # 阴晴回归头（输出范围[-1,1] 的映射可以在 loss 或后处理里处理）
        self.sunny_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.Hardswish(inplace=True),
            nn.Linear(128, 1),
        )

        # 降雨分类头（三分类）
        self.rain_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.1, inplace=True),
            nn.Linear(256, 3)
        )

    def forward(self, x, run_sunny: bool = True):
        # 共享特征提取
        shared_features = self.shared_layers(x)

        # ========== 降雨分类分支（始终执行） ==========
        rain_feat = self.rain_block(shared_features)
        rain_feat = self.ECA_attention(rain_feat)
        rain_out = self.avgpool(rain_feat)
        rain_out = torch.flatten(rain_out, 1)
        rain_out = self.rain_head(rain_out)

        # ========== 阴晴回归分支（条件执行） ==========
        sunny_out = None
        if run_sunny:
            sunny_feat = self.sunny_block(shared_features)
            sunny_feat = self.Cor_attention(sunny_feat)
            sunny_out = self.avgpool(sunny_feat)
            sunny_out = torch.flatten(sunny_out, 1)
            sunny_out = self.sunny_head(sunny_out).squeeze(1)

        return sunny_out, rain_out
def calculate_model_params(model):
    """
    计算模型的参数量

    参数:
        model (nn.Module): PyTorch模型

    返回:
        dict: 包含总参数量、可训练参数量和冻结参数量的字典
    """
    total_params = 0
    trainable_params = 0
    frozen_params = 0

    # 遍历所有参数
    for name, param in model.named_parameters():
        params_count = param.numel()
        total_params += params_count

        if param.requires_grad:
            trainable_params += params_count
        else:
            frozen_params += params_count

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params
    }

# 使用示例
if __name__ == "__main__":
    # 创建模型实例
    model = WeatherMobileNetV3(pretrained=True, num_unshared_blocks=3)

    # 计算参数量
    params = calculate_model_params(model)

    # 打印结果
    print(f"模型参数量统计:")
    print(f"总参数量: {params['total_params']:,}")
    print(f"可训练参数量: {params['trainable_params']:,} ({params['trainable_params']/params['total_params']*100:.2f}%)")
    print(f"冻结参数量: {params['frozen_params']:,} ({params['frozen_params']/params['total_params']*100:.2f}%)")
