"""Resolve dataset paths for both the local project layout and the public repo."""
from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent


def _roots():
    configured = os.environ.get("SKY_CMWRN_DATA_ROOT")
    roots = []
    if configured:
        roots.append(Path(configured))
    roots.extend([
        PROJECT_ROOT / "data",
        PROJECT_ROOT.parent / "data",
        PROJECT_ROOT / "SPD",
        PROJECT_ROOT.parent / "SPD",
        PROJECT_ROOT / "WCID",
        PROJECT_ROOT.parent / "WCID",
        PROJECT_ROOT / "NSLSD",
        PROJECT_ROOT.parent / "NSLSD",
    ])
    return list(dict.fromkeys(path for path in roots if path.exists()))


def resolve_dataset_csv(filename: str) -> Path:
    candidates = [
        PROJECT_ROOT / "datasets" / filename,
        PROJECT_ROOT.parent / "datasets" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {filename}. Searched:\n{searched}")


def resolve_image_root(dataset: str) -> Path:
    for root in _roots():
        if dataset == "sky" and (root / "no_sky").is_dir() and (root / "weather").is_dir():
            return root
        if dataset == "weather" and (root / "weather").is_dir():
            return root / "weather"
        if dataset == "nosky" and (root / "noskyto").is_dir():
            return root / "noskyto"
        if dataset == "nosky" and root.name.lower() == "nslsd":
            return root
    searched = "\n".join(str(path) for path in _roots())
    raise FileNotFoundError(f"Could not locate image directory for {dataset}. Searched roots:\n{searched}")
