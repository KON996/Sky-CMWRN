from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import torch

from data_loader import get_dataloaders
from EfficientNetV2Withattention import (
    EfficientNetV2ClassificationWithAttention,
    EfficientNetV2RegressionWithAttention,
)
from new_config import Config


SCRIPT_DIR = Path(__file__).resolve().parent


def _load_state_dict(model, model_path, device):
    checkpoint = torch.load(str(model_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict)


def _regression_metrics(preds, targets):
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)

    rmse = float(np.sqrt(np.mean((targets - preds) ** 2)))
    corr = float(np.corrcoef(preds, targets)[0, 1]) if len(preds) > 1 else float("nan")
    sagr = float(np.mean(np.sign(preds) == np.sign(targets)))

    mean_pred = np.mean(preds)
    mean_target = np.mean(targets)
    var_pred = np.var(preds, ddof=1) if len(preds) > 1 else 0.0
    var_target = np.var(targets, ddof=1) if len(targets) > 1 else 0.0
    covariance = np.cov(preds, targets)[0, 1] if len(preds) > 1 else 0.0
    denominator = var_pred + var_target + (mean_pred - mean_target) ** 2
    ccc = float((2 * covariance) / denominator) if denominator else float("nan")

    return rmse, corr, sagr, ccc


def test_regression(model, test_loader, device, model_path=SCRIPT_DIR / "best_regression_model.pth"):
    _load_state_dict(model, model_path, device)
    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, sunny_degrees, _ in test_loader:
            images = images.to(device)
            outputs = model(images).detach().cpu().numpy()
            all_preds.extend(np.asarray(outputs).reshape(-1))
            all_targets.extend(sunny_degrees.cpu().numpy().reshape(-1))

    rmse, corr, sagr, ccc = _regression_metrics(all_preds, all_targets)

    print("\nRegression Metrics")
    print(f"Samples: {len(all_targets)}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Pearson: {corr:.4f}")
    print(f"SAGR: {sagr:.4f}")
    print(f"CCC: {ccc:.4f}")

    return {
        "RMSE": rmse,
        "Pearson": corr,
        "SAGR": sagr,
        "CCC": ccc,
    }


def test_classification(model, test_loader, device, model_path=SCRIPT_DIR / "best_classification_model.pth"):
    _load_state_dict(model, model_path, device)
    model.to(device)
    model.eval()

    total = 0
    correct = 0
    class_total = [0] * Config.NUM_CLASSES
    class_correct = [0] * Config.NUM_CLASSES

    with torch.no_grad():
        for images, _, rain_classes in test_loader:
            images = images.to(device)
            rain_classes = rain_classes.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += rain_classes.size(0)
            correct += (predictions == rain_classes).sum().item()

            for label, prediction in zip(rain_classes.cpu().tolist(), predictions.cpu().tolist()):
                class_total[label] += 1
                if label == prediction:
                    class_correct[label] += 1

    accuracy = correct / total if total else 0.0
    random_accuracy = 1 / Config.NUM_CLASSES
    normalized_accuracy = (accuracy - random_accuracy) / (1 - random_accuracy)

    print("\nClassification Metrics")
    print(f"Samples: {total}")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    print(f"Normalized Accuracy: {normalized_accuracy:.4f}")
    for class_id in range(Config.NUM_CLASSES):
        class_acc = class_correct[class_id] / class_total[class_id] if class_total[class_id] else 0.0
        print(
            f"Class {class_id} Accuracy: "
            f"{class_acc:.4f} ({class_correct[class_id]}/{class_total[class_id]})"
        )

    return {
        "Accuracy": accuracy,
        "Normalized_Accuracy": normalized_accuracy,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders()

    with redirect_stdout(StringIO()):
        reg_model = EfficientNetV2RegressionWithAttention(pretrained=False)
    test_regression(reg_model, test_loader, device)

    with redirect_stdout(StringIO()):
        cls_model = EfficientNetV2ClassificationWithAttention(
            num_classes=Config.NUM_CLASSES,
            pretrained=False,
        )
    test_classification(cls_model, test_loader, device)


if __name__ == "__main__":
    main()
