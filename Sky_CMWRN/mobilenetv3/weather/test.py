from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import torch

from config import Config
from dataset import get_dataloaders
from Moretask_Mobile import WeatherMobileNetV3


SCRIPT_DIR = Path(__file__).resolve().parent
NUM_CLASSES = 3
CLASS_NAMES = {
    0: "no_rain",
    1: "light_or_moderate_rain",
    2: "heavy_rain",
}


def _load_state_dict(model, model_path, device):
    state_dict = torch.load(str(model_path), map_location=device)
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


def test(model_path=SCRIPT_DIR / "sunandrainy_best_model.pth"):
    device = Config.DEVICE
    with redirect_stdout(StringIO()):
        model = WeatherMobileNetV3(pretrained=False, num_unshared_blocks=3).to(device)
    _load_state_dict(model, Path(model_path), device)
    model.eval()

    _, _, test_loader = get_dataloaders()

    sunny_preds = []
    sunny_targets_all = []
    rain_correct = 0
    total = 0
    class_total = [0] * NUM_CLASSES
    class_correct = [0] * NUM_CLASSES

    with torch.no_grad():
        for images, sunny_targets, rain_targets in test_loader:
            images = images.to(device)
            sunny_targets = sunny_targets.to(device)
            rain_targets = rain_targets.to(device)

            sunny_outputs, rain_outputs = model(images)
            rain_predictions = rain_outputs.argmax(dim=1)

            sunny_preds.extend(sunny_outputs.detach().cpu().numpy().reshape(-1))
            sunny_targets_all.extend(sunny_targets.cpu().numpy().reshape(-1))

            total += rain_targets.size(0)
            rain_correct += (rain_predictions == rain_targets).sum().item()

            for label, prediction in zip(rain_targets.cpu().tolist(), rain_predictions.cpu().tolist()):
                class_total[label] += 1
                if label == prediction:
                    class_correct[label] += 1

    sunny_rmse, sunny_corr, sunny_sagr, sunny_ccc = _regression_metrics(
        sunny_preds,
        sunny_targets_all,
    )
    rain_accuracy = rain_correct / total if total else 0.0
    normalized_accuracy = (rain_accuracy - 1 / NUM_CLASSES) / (1 - 1 / NUM_CLASSES)

    print("\nMobileNetV3 Weather Test Metrics")
    print(f"Samples: {total}")
    print(f"Sunny RMSE: {sunny_rmse:.4f}")
    print(f"Sunny Pearson: {sunny_corr:.4f}")
    print(f"Sunny SAGR: {sunny_sagr:.4f}")
    print(f"Sunny CCC: {sunny_ccc:.4f}")
    print(f"Rain Accuracy: {rain_accuracy:.4f} ({rain_correct}/{total})")
    print(f"Rain Normalized Accuracy: {normalized_accuracy:.4f}")
    for class_id in range(NUM_CLASSES):
        class_acc = class_correct[class_id] / class_total[class_id] if class_total[class_id] else 0.0
        print(
            f"Class {class_id} ({CLASS_NAMES[class_id]}) Accuracy: "
            f"{class_acc:.4f} ({class_correct[class_id]}/{class_total[class_id]})"
        )


if __name__ == "__main__":
    test()
