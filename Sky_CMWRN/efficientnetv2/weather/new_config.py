import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import resolve_dataset_csv, resolve_image_root

class Config:
    # 数据集配置
    DATA_CSV = str(resolve_dataset_csv("weather_dataset.csv"))
    IMAGE_DIR = str(resolve_image_root("weather"))
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 4

    # 训练配置
    REGRESSION_LR = 1e-4
    CLASSIFICATION_LR = 1e-4
    WEIGHT_DECAY = 1e-4
    REGRESSION_EPOCHS = 50
    CLASSIFICATION_EPOCHS = 50

    # 模型配置
    MODEL_SAVE_PATH = 'sunandrainy_best_model.pth'

    # 分类任务参数
    NUM_CLASSES = 3  # 降雨强度的类别数

    # 数据归一化参数
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    # 模型保存路径
    REGRESSION_MODEL_PATH = 'best_regression_model.pth'
    CLASSIFICATION_MODEL_PATH = 'best_classification_model.pth'
