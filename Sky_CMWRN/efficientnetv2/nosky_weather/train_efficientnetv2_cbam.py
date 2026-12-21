import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from EfficientNetV2_CBAM import get_model
from weather_dataset import get_dataloaders


SCRIPT_DIR = Path(__file__).resolve().parent
WEIGHT_PATH = SCRIPT_DIR / "efficientnetv2_cbam_best.pth"
RESULTS_DIR = SCRIPT_DIR / "train_result"


def evaluate(model, data_loader, criterion, device, desc):
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc=desc):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            running_loss += loss.item()
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    return running_loss / len(data_loader), correct / total if total else 0.0


def save_curves(train_losses, val_losses, train_accs, val_accs):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("EfficientNetV2-CBAM Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS_DIR / "efficientnetv2_cbam_loss_curve.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accs, label="Train Accuracy")
    plt.plot(epochs, val_accs, label="Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("EfficientNetV2-CBAM Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS_DIR / "efficientnetv2_cbam_accuracy_curve.png")
    plt.close()


def train(epochs=50, lr=1e-4, weight_decay=1e-4):
    train_loader, val_loader, _ = get_dataloaders()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        verbose=True,
    )

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total = 0
        correct = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]"):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            predictions = outputs.argmax(dim=1)
            running_loss += loss.item()
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total if total else 0.0
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, f"Epoch {epoch + 1}/{epochs} [Val]")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"New best val accuracy: {best_val_acc:.4f}")

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")
        print(f"Elapsed: {int(elapsed // 60)} m {int(elapsed % 60)} s")
        scheduler.step(val_loss)

    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), WEIGHT_PATH)
    save_curves(train_losses, val_losses, train_accs, val_accs)
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Saved best model to: {WEIGHT_PATH}")


if __name__ == "__main__":
    train()
