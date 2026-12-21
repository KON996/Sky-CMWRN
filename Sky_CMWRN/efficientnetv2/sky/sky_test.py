from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO

import torch

from sky_dataset import get_dataloaders
from sky_Efficientnetv2_net import EfficientNetV2SkyClassifier


SCRIPT_DIR = Path(__file__).resolve().parent
NUM_CLASSES = 2
CLASS_NAMES = {
    0: "no_sky",
    1: "sky",
}


def _load_state_dict(model, model_path, device):
    checkpoint = torch.load(str(model_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict)


def test_model(model_path=SCRIPT_DIR / "sky_best_model.pth"):
    _, _, test_loader = get_dataloaders()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with redirect_stdout(StringIO()):
        model = EfficientNetV2SkyClassifier(pretrained=False).to(device)
    _load_state_dict(model, Path(model_path), device)
    model.eval()

    total = 0
    correct = 0
    class_total = [0] * NUM_CLASSES
    class_correct = [0] * NUM_CLASSES

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

            for label, prediction in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                class_total[label] += 1
                if label == prediction:
                    class_correct[label] += 1

    accuracy = correct / total if total else 0.0
    normalized_accuracy = (accuracy - 1 / NUM_CLASSES) / (1 - 1 / NUM_CLASSES)

    print("\nSky EfficientNetV2 Test Metrics")
    print(f"Samples: {total}")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    print(f"Normalized Accuracy: {normalized_accuracy:.4f}")
    for class_id in range(NUM_CLASSES):
        class_acc = class_correct[class_id] / class_total[class_id] if class_total[class_id] else 0.0
        print(
            f"Class {class_id} ({CLASS_NAMES[class_id]}) Accuracy: "
            f"{class_acc:.4f} ({class_correct[class_id]}/{class_total[class_id]})"
        )


if __name__ == "__main__":
    test_model()
