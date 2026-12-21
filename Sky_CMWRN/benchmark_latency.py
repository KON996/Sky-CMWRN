import argparse
import csv
import json
import os
import platform
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import torch
import torchvision
import weather_recognition_system as app


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES = Path(os.environ.get("SKY_CMWRN_LATENCY_IMAGES", PROJECT_DIR / "test_images"))
DEFAULT_OUTPUT = PROJECT_DIR / "test_result" / "inference_latency"
ARCHITECTURES = {"server": "efficientnetv2", "edge": "mobilenetv3"}
SCENES = {"WCID": True, "NSLSD": False}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGES_PER_SCENE = 50


@dataclass
class Sample:
    scene: str
    path: Path


@dataclass
class Measurement:
    architecture: str
    repeat: int
    scene: str
    filename: str
    expected_has_sky: bool
    predicted_has_sky: bool
    latency_ms: float


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark single-image weather cascade latency.")
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES, help="Parent of WCID and NSLSD.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Parent for dated result folders.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--repeats", type=int, default=3, help="Measured passes over all 100 images per architecture.")
    parser.add_argument("--warmup-per-scene", type=int, default=10, help="Warmup images per scene and architecture.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 1 <= args.warmup_per_scene <= IMAGES_PER_SCENE:
        parser.error(f"--warmup-per-scene must be between 1 and {IMAGES_PER_SCENE}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    return args


def prepare_samples(images_dir):
    samples = []
    for scene in SCENES:
        scene_dir = images_dir / scene
        paths = sorted(path for path in scene_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if len(paths) != IMAGES_PER_SCENE:
            raise ValueError(f"Expected {IMAGES_PER_SCENE} images in {scene_dir}, found {len(paths)}")
        samples.extend(Sample(scene, path) for path in paths)
    return samples


def measure(pipeline, samples, repeats, warmup_per_scene, seed):
    device = app.DEVICE

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    warmup = [sample for scene in SCENES for sample in [s for s in samples if s.scene == scene][:warmup_per_scene]]
    for arch in ARCHITECTURES.values():
        pipeline.get_bundle(arch)
        for sample in warmup:
            pipeline.predict(sample.path, arch)
        synchronize()

    started = None

    def start_timer(_module, _inputs):
        # Both input tensors are ready when the sky model starts.
        nonlocal started
        synchronize()
        started = perf_counter_ns()

    measurements = []
    rng = random.Random(seed)
    architectures = list(ARCHITECTURES.items())
    for repeat in range(1, repeats + 1):
        ordered_samples = samples.copy()
        rng.shuffle(ordered_samples)
        for label, arch in architectures:
            hook = pipeline.get_bundle(arch)["sky"].register_forward_pre_hook(start_timer)
            try:
                for sample in ordered_samples:
                    started = None
                    result = pipeline.predict(sample.path, arch)
                    synchronize()
                    finished = perf_counter_ns()
                    if started is None:
                        raise RuntimeError(f"Sky model timer did not fire for {sample.path}")
                    measurements.append(Measurement(
                        label, repeat, sample.scene, sample.path.name,
                        SCENES[sample.scene], result["has_sky"], (finished - started) / 1_000_000,
                    ))
            finally:
                hook.remove()
            print(f"Measured {label} pass {repeat}/{repeats} ({len(ordered_samples)} images)", flush=True)
        architectures.reverse()
    return measurements


def summarize(measurements):
    summary = []
    for label in ARCHITECTURES:
        for scene in (*SCENES, "overall"):
            group = [row for row in measurements if row.architecture == label and (scene == "overall" or row.scene == scene)]
            summary.append({
                "architecture": label,
                "scene": scene,
                "images": len({(row.scene, row.filename) for row in group}),
                "measurements": len(group),
                "mean_ms_per_image": mean(row.latency_ms for row in group),
                "routing_mismatch_measurements": sum(row.expected_has_sky != row.predicted_has_sky for row in group),
            })
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.device != "auto":
        app.DEVICE = torch.device(args.device)
    device = app.DEVICE
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    seed = 42
    input_shape = list(app.SKY_TRANSFORM.transforms[0].size)
    print(f"Device: {device} ({device_name}); input: {input_shape}; batch size: 1", flush=True)
    samples = prepare_samples(args.images_dir)
    pipeline = app.WeatherPipeline()
    measurements = measure(pipeline, samples, args.repeats, args.warmup_per_scene, seed)
    summary = summarize(measurements)

    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    write_csv(run_dir / "per_image.csv", [asdict(row) for row in measurements])
    write_csv(run_dir / "summary.csv", summary)
    metadata = {
        "images_dir": str(args.images_dir.resolve()),
        "images_per_scene": IMAGES_PER_SCENE,
        "device": str(device),
        "device_name": device_name,
        "os": platform.platform(),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "cuda_version": torch.version.cuda if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "input_size": input_shape,
        "batch_size": 1,
        "repeats": args.repeats,
        "warmup_per_scene": args.warmup_per_scene,
        "order_seed": seed,
        "timing_scope": "Sky-model forward pre-hook through cascade prediction results (including postprocessing).",
        "weights": {
            label: {key: str(path) for key, path in app.ARCHITECTURES[arch].items() if key.endswith("_weight")}
            for label, arch in ARCHITECTURES.items()
        },
    }
    (run_dir / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in summary:
        print(f"{row['architecture']:>6} {row['scene']:<7} {row['mean_ms_per_image']:>8.3f} ms/image")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
