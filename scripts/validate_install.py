#!/usr/bin/env python3
"""Validate the MuseTalk Studio runtime without downloading or modifying anything."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSE = ROOT / "MuseTalk"

REQUIRED_MODELS = {
    "MuseTalk 1.5 UNet": ("models/musetalkV15/unet.pth", 2_500_000_000),
    "MuseTalk config": ("models/musetalkV15/musetalk.json", 100),
    "SD VAE config": ("models/sd-vae/config.json", 100),
    "SD VAE weights": ("models/sd-vae/diffusion_pytorch_model.bin", 250_000_000),
    "Whisper config": ("models/whisper/config.json", 100),
    "Whisper weights": ("models/whisper/pytorch_model.bin", 100_000_000),
    "Whisper preprocessor config": ("models/whisper/preprocessor_config.json", 100),
    "DWPose weights": ("models/dwpose/dw-ll_ucoco_384.pth", 300_000_000),
    "BiSeNet face parsing weights": ("models/face-parse-bisent/79999_iter.pth", 40_000_000),
    "ResNet18 face parsing weights": ("models/face-parse-bisent/resnet18-5c106cde.pth", 40_000_000),
}
EXPECTED_VERSIONS = {
    "torch": "2.0.1",
    "torchvision": "0.15.2",
    "torchaudio": "2.0.2",
    "transformers": "4.39.2",
    "huggingface-hub": "0.30.2",
    "mmcv": "2.0.1",
    "mmengine": "0.10.7",
    "mmdet": "3.1.0",
    "mmpose": "1.1.0",
}
REQUIRED_MODULES = (
    "torch", "torchvision", "torchaudio", "diffusers", "transformers",
    "huggingface_hub", "mmcv", "mmengine", "mmdet", "mmpose",
    "cv2", "librosa", "fastapi", "uvicorn", "yaml",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-only", action="store_true", help="Validate model files and paths only.")
    parser.add_argument("--require-cuda", action="store_true", help="Fail unless PyTorch can access an NVIDIA CUDA GPU.")
    args = parser.parse_args()

    errors: list[str] = []
    print(f"Repository: {ROOT}")
    print(f"MuseTalk root: {MUSE}")

    inference = MUSE / "scripts" / "inference.py"
    if not inference.is_file():
        errors.append(f"MuseTalk inference source missing: {inference}")

    for label, (relative, minimum) in REQUIRED_MODELS.items():
        path = MUSE / relative
        if not path.is_file():
            errors.append(f"{label} missing: {path}")
        elif path.stat().st_size < minimum:
            errors.append(f"{label} looks incomplete ({path.stat().st_size:,} bytes): {path}")
        else:
            print(f"[OK] {label}: {path.stat().st_size:,} bytes")

    json_configs = (
        MUSE / "models/musetalkV15/musetalk.json",
        MUSE / "models/sd-vae/config.json",
        MUSE / "models/whisper/config.json",
        MUSE / "models/whisper/preprocessor_config.json",
    )
    for config in json_configs:
        if config.is_file():
            try:
                json.loads(config.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                errors.append(f"Invalid JSON in {config}: {exc}")

    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            errors.append(f"{binary} is not available on PATH.")

    if not args.models_only:
        for module in REQUIRED_MODULES:
            try:
                available = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError):
                available = False
            if not available:
                errors.append(f"Python dependency is missing: {module}")
            else:
                print(f"[OK] Python module: {module}")

        for package, expected in EXPECTED_VERSIONS.items():
            try:
                installed = version(package).split("+", 1)[0]
            except PackageNotFoundError:
                continue
            if installed != expected:
                errors.append(f"Dependency version mismatch for {package}: expected {expected}, found {installed}.")
            else:
                print(f"[OK] Version {package}: {installed}")

        try:
            import torch
            print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
            cuda = torch.cuda.is_available()
            print(f"CUDA available: {cuda}")
            if cuda:
                print(f"GPU: {torch.cuda.get_device_name(0)}")
                print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")
            elif args.require_cuda or os.getenv("USE_CUDA", "auto").lower() in {"1", "true", "yes"}:
                errors.append("CUDA was required but torch.cuda.is_available() is False. Check NVIDIA drivers and the CUDA PyTorch wheel.")
        except Exception as exc:
            errors.append(f"PyTorch could not initialize: {type(exc).__name__}: {exc}")

    if errors:
        print("\nVALIDATION FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("\nVALIDATION PASSED: paths, checkpoints, and runtime prerequisites are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
