import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from data_loader import get_dataloaders
from Alex_models import AlexNetRegression, AlexNetClassification
from Lenet_models import LeNetRegression, LeNetClassification
from Googlenet import GoogleNetRegression, GoogleNetClassification
from EfficientNetV2Withattention import EfficientNetV2RegressionWithAttention, EfficientNetV2ClassificationWithAttention
from EfficientNetV2 import EfficientNetV2Regression, EfficientNetV2Classification
from Mobilenetv3 import MobileNetV3Regression, MobileNetV3Classification
from Resnet50 import ResNet50Regression, ResNet50Classification
from Resnet101 import ResNet101Regression, ResNet101Classification
from new_config import Config
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np

def train_regression(model, train_loader, val_loader, optimizer, criterion, device, epochs=20):
    """训练回归模型"""
    model.to(device)
    best_val_loss = float('inf')
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    # 训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        # 训练阶段
        for images, sunny_degrees, _ in tqdm(train_loader, desc=f"Regression Epoch {epoch+1}/{epochs}"):
            images, sunny_degrees = images.to(device), sunny_degrees.to(device)

            optimizer.zero_grad()
            outputs = model(images).squeeze()
            loss = criterion(outputs, sunny_degrees)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        # 验证阶段
        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            for images, sunny_degrees, _ in val_loader:
                images, sunny_degrees = images.to(device), sunny_degrees.to(device)
                outputs = model(images).squeeze()
                loss = criterion(outputs, sunny_degrees)
                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), Config.REGRESSION_MODEL_PATH)
            print(f"Saved best regression model to {Config.REGRESSION_MODEL_PATH}")

    print("Regression training completed")

def train_classification(model, train_loader, val_loader, optimizer, criterion, device, epochs=20):
    """训练分类模型"""
    model.to(device)
    best_val_acc = 0.0
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    # 训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        # 训练阶段
        for images, _, rain_classes in tqdm(train_loader, desc=f"Classification Epoch {epoch+1}/{epochs}"):
            images, rain_classes = images.to(device), rain_classes.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, rain_classes)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += rain_classes.size(0)
            correct += (predicted == rain_classes).sum().item()

        train_loss /= len(train_loader.dataset)
        train_acc = correct / total

        # 验证阶段
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        model.eval()
        with torch.no_grad():
            for images, _, rain_classes in val_loader:
                images, rain_classes = images.to(device), rain_classes.to(device)
                outputs = model(images)
                loss = criterion(outputs, rain_classes)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += rain_classes.size(0)
                val_correct += (predicted == rain_classes).sum().item()

        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / val_total
        scheduler.step(val_loss)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), Config.CLASSIFICATION_MODEL_PATH)
            print(f"Saved best classification model to {Config.CLASSIFICATION_MODEL_PATH}")

    print("Classification training completed")

def main():
    # 配置设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 获取数据加载器
    train_loader, val_loader, _ = get_dataloaders()

    # # 训练回归模型
    # print("\n" + "="*50)
    # print("Training Regression Model")
    # print("="*50)
    # # reg_model = AlexNetRegression()
    # # reg_model = LeNetRegression()
    # # reg_model = GoogleNetRegression(pretrained=True)
    # # reg_model = ResNet101Regression(pretrained=True)
    # # reg_model = ViTRegression()
    # # reg_model = EfficientNetV2Regression()
    # reg_model = EfficientNetV2RegressionWithAttention()
    # # reg_model = MobileNetV3Regression()
    # # reg_model = ResNet18Regression()
    # # reg_model = ResNet50Regression()
    # reg_optimizer = optim.Adam(reg_model.parameters(), lr=Config.REGRESSION_LR, weight_decay=Config.WEIGHT_DECAY)
    # reg_criterion = nn.MSELoss()
    #
    # train_regression(
    #     model=reg_model,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     optimizer=reg_optimizer,
    #     criterion=reg_criterion,
    #     device=device,
    #     epochs=Config.REGRESSION_EPOCHS
    # )

    # 训练分类模型
    print("\n" + "="*50)
    print("Training Classification Model")
    print("="*50)
    # cls_model = AlexNetClassification(num_classes=Config.NUM_CLASSES)
    # cls_model = LeNetClassification(num_classes=Config.NUM_CLASSES)
    # cls_model = GoogleNetClassification(num_classes=Config.NUM_CLASSES, pretrained=True)
    # cls_model = ResNet101Classification(num_classes=Config.NUM_CLASSES, pretrained=True)
    # cls_model = ViTClassification(num_classes=Config.NUM_CLASSES)
    # cls_model = EfficientNetV2Classification(num_classes=Config.NUM_CLASSES)
    cls_model = EfficientNetV2ClassificationWithAttention(num_classes=Config.NUM_CLASSES)
    # cls_model = MobileNetV3Classification(num_classes=Config.NUM_CLASSES)
    # cls_model = ResNet18Classification(num_classes=Config.NUM_CLASSES)
    # cls_model = ResNet50Classification(num_classes=Config.NUM_CLASSES)
    cls_optimizer = optim.Adam(cls_model.parameters(), lr=Config.CLASSIFICATION_LR,  weight_decay=Config.WEIGHT_DECAY)
    # cls_criterion = nn.CrossEntropyLoss()
    # 从训练集DataFrame中提取所有雨天类别标签 (第3列是rain_class)逆频率加权
    rain_labels = pd.read_csv(Config.DATA_CSV).iloc[train_loader.dataset.df.index, 2].values
    # 计算类别权重 (处理可能存在的缺失类别)
    all_possible_classes = np.unique(pd.read_csv(Config.DATA_CSV).iloc[:, 2])  # 从完整数据集中获取所有可能类别
    class_weights = compute_class_weight(
        'balanced',
        classes=all_possible_classes,  # 确保覆盖所有可能类别
        y=rain_labels
    )
    # 转换为Tensor并发送到设备
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    # 初始化损失函数
    cls_criterion = nn.CrossEntropyLoss(weight=class_weights)


    train_classification(
        model=cls_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=cls_optimizer,
        criterion=cls_criterion,
        device=device,
        epochs=Config.CLASSIFICATION_EPOCHS
    )

    print("\nTraining completed for both models!")

if __name__ == "__main__":
    main()