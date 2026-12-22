"""Shared fixtures: a tiny synthetic DRIVE-layout dataset and config factory."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _write_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)


def _write_binary(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((array > 0).astype(np.uint8) * 255, mode="L").save(path)


def synth_sample(rng: np.random.Generator, size: int = 48):
    img = (rng.random((size, size, 3)) * 40 + 60).astype(np.uint8)
    mask = np.zeros((size, size), np.uint8)
    for _ in range(2):
        y = int(rng.integers(5, size - 8))
        x0 = int(rng.integers(0, 8))
        x1 = int(rng.integers(size - 12, size))
        mask[y:y + 3, x0:x1] = 1
    x = int(rng.integers(8, size - 8))
    y0 = int(rng.integers(0, 6))
    y1 = int(rng.integers(size - 10, size))
    mask[y0:y1, x:x + 3] = 1
    img[mask > 0] = 210
    fov = np.zeros((size, size), bool)
    fov[1:-1, 1:-1] = True
    return img, mask, fov


def make_synthetic_drive(root: Path, n_train: int = 6, n_test: int = 2, size: int = 48, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = Path(root) / "DRIVE"
    for i in range(n_train):
        sid = str(21 + i)
        img, mask, fov = synth_sample(rng, size)
        _write_rgb(base / "training" / "images" / f"{sid}_training.tif", img)
        _write_binary(base / "training" / "1st_manual" / f"{sid}_manual1.gif", mask)
        _write_binary(base / "training" / "mask" / f"{sid}_training_mask.gif", fov)
    for i in range(n_test):
        sid = f"{i + 1:02d}"
        img, mask, fov = synth_sample(rng, size)
        _write_rgb(base / "test" / "images" / f"{sid}_test.tif", img)
        _write_binary(base / "test" / "1st_manual" / f"{sid}_manual1.gif", mask)
        _write_binary(base / "test" / "mask" / f"{sid}_test_mask.gif", fov)
    return base


def _deep_update(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


@pytest.fixture(scope="session")
def mini_drive(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("udgw_data")
    make_synthetic_drive(root)
    return root / "DRIVE"


@pytest.fixture
def config_factory(mini_drive, tmp_path):
    """Build a RunConfig dict pointing at the synthetic dataset and at tmp_path."""

    def _make(**overrides) -> dict:
        base = {
            "name": "unit_unet",
            "seed": 1,
            "dataset": "DRIVE",
            "data_root": str(mini_drive.parent),
            "output_dir": str(tmp_path / "runs"),
            "protocol_dir": str(tmp_path / "protocol"),
            "split": {"strategy": "image", "val_fraction": 0.34, "split_seed": 3407},
            "model": {"name": "unet", "params": {"base_channels": 4, "in_channels": 3, "out_channels": 1}},
            "loss": {"name": "bce"},
            "optim": {"name": "adam", "lr": 1e-3, "weight_decay": 0.0},
            "schedule": {"name": "cosine", "unit": "update", "eta_min": 1e-5, "warmup_updates": 0},
            "train": {
                "epochs": 2, "patches_per_epoch": 8, "batch_size": 2, "grad_accum": 2,
                "amp": False, "num_workers": 0, "early_stop_patience": 0, "ema_decay": 0.0,
                "deterministic": True, "save_every": 2,
            },
            "patch": {"size": 16, "foreground_fraction": 0.5, "augment": True},
            "infer": {"patch_size": 16, "stride": 8, "batch_size": 8, "amp": False},
            "select": {"metric": "macro_auc", "threshold": 0.5},
        }
        return _deep_update(base, overrides)

    return _make
