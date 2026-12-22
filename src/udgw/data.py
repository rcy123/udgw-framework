"""Dataset discovery, preprocessing, patch sampling and torch datasets.

The layout of the four public datasets is fixed by a small discovery function
per dataset.  Paths are resolved from a data root (``$UDGW_DATA_ROOT`` or the
config), so the repository contains no machine-specific paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .protocol import Sample


class DataError(RuntimeError):
    """Raised when a dataset layout or an image is malformed."""


# ------------------------------------------------------------------- discovery
@dataclass(frozen=True)
class DatasetIndex:
    name: str
    samples: tuple[Sample, ...]
    official_test_ids: tuple[str, ...]

    def get(self, sample_id: str) -> Sample:
        for sample in self.samples:
            if sample.id == sample_id:
                return sample
        raise DataError(f"{self.name}: unknown sample id {sample_id!r}")

    def ids(self) -> list[str]:
        return [s.id for s in self.samples]

    def official_test(self) -> list[str]:
        return list(self.official_test_ids)

    def map(self) -> dict[str, Sample]:
        return {s.id: s for s in self.samples}


def _require(path: Path, what: str) -> Path:
    if not Path(path).exists():
        raise DataError(f"missing {what}: {path}")
    return Path(path)


def _discover_drive(root: Path) -> DatasetIndex:
    base = root / "DRIVE"
    samples: list[Sample] = []
    official: list[str] = []
    tr = base / "training"
    for img in sorted((tr / "images").glob("*_training.tif")):
        sid = img.name[: -len("_training.tif")]
        samples.append(Sample(
            id=sid, subject=sid, image=str(_require(img, "DRIVE train image")),
            mask=str(_require(tr / "1st_manual" / f"{sid}_manual1.gif", "DRIVE train mask")),
            fov=str(_require(tr / "mask" / f"{sid}_training_mask.gif", "DRIVE train FOV")),
        ))
    te = base / "test"
    for img in sorted((te / "images").glob("*_test.tif")):
        sid = img.name[: -len("_test.tif")]
        samples.append(Sample(
            id=sid, subject=sid, image=str(_require(img, "DRIVE test image")),
            mask=str(_require(te / "1st_manual" / f"{sid}_manual1.gif", "DRIVE test mask")),
            fov=str(_require(te / "mask" / f"{sid}_test_mask.gif", "DRIVE test FOV")),
        ))
        official.append(sid)
    if not samples:
        raise DataError(f"DRIVE: no images under {base}")
    return DatasetIndex("DRIVE", tuple(samples), tuple(sorted(official)))


STARE_OFFICIAL_TEST = ("im0255", "im0291", "im0319", "im0324")


def _discover_stare(root: Path) -> DatasetIndex:
    base = root / "STARE"
    samples: list[Sample] = []
    for img in sorted((base / "images").glob("im*.ppm")):
        sid = img.name[: -len(".ppm")]
        num = sid[2:]
        fov = base / "mask" / f"mask_{num}.png"
        samples.append(Sample(
            id=sid, subject=sid, image=str(_require(img, "STARE image")),
            mask=str(_require(base / "1st_labels_ah" / f"{sid}.ah.ppm", "STARE mask")),
            fov=str(_require(fov, "STARE FOV")) if fov.exists() else None,
        ))
    ids = {s.id for s in samples}
    official = tuple(sorted(set(STARE_OFFICIAL_TEST) & ids))
    if len(official) != len(STARE_OFFICIAL_TEST):
        raise DataError(f"STARE: official test images missing; found {official}")
    return DatasetIndex("STARE", tuple(samples), official)


CHASEDB1_OFFICIAL_TEST_SUBJECTS = ("11", "12", "13", "14")


def _discover_chasedb1(root: Path) -> DatasetIndex:
    base = root / "CHASEDB1"
    samples: list[Sample] = []
    official: list[str] = []
    for img in sorted((base / "images").glob("Image_*.jpg")):
        sid = img.name[: -len(".jpg")]
        subject = sid.split("_")[1][:2]
        samples.append(Sample(
            id=sid, subject=subject, image=str(_require(img, "CHASEDB1 image")),
            mask=str(_require(base / "1st_label" / f"{sid}_1stHO.png", "CHASEDB1 mask")),
            fov=str(_require(base / "mask" / f"{sid}.png", "CHASEDB1 FOV")),
        ))
        if subject in CHASEDB1_OFFICIAL_TEST_SUBJECTS:
            official.append(sid)
    return DatasetIndex("CHASEDB1", tuple(samples), tuple(sorted(official)))


HRF_SUBSETS = ("healthy", "diabetic_retinopathy", "glaucoma")


def _discover_hrf(root: Path) -> DatasetIndex:
    base = root / "HRF"
    samples: list[Sample] = []
    for subset in HRF_SUBSETS:
        by_stem = {}
        for pattern in ("*.jpg", "*.JPG"):
            for img in (base / subset).glob(pattern):
                by_stem.setdefault(img.stem, img)  # case-insensitive filesystems list .JPG twice
        for stem in sorted(by_stem):
            img = by_stem[stem]
            sid = f"{subset}/{stem}"
            samples.append(Sample(
                id=sid, subject=sid, image=str(_require(img, "HRF image")),
                mask=str(_require(base / f"{subset}_manualsegm" / f"{stem}.tif", "HRF mask")),
                fov=None,
            ))
    if not samples:
        raise DataError(f"HRF: no images under {base}")
    return DatasetIndex("HRF", tuple(samples), tuple(sorted(s.id for s in samples)))


_DISCOVER = {
    "DRIVE": _discover_drive,
    "STARE": _discover_stare,
    "CHASEDB1": _discover_chasedb1,
    "HRF": _discover_hrf,
}


def discover(root: str | Path, dataset: str) -> DatasetIndex:
    if dataset not in _DISCOVER:
        raise DataError(f"unknown dataset {dataset!r}")
    return _DISCOVER[dataset](Path(root))


# ------------------------------------------------------------- image reading
def load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def load_mask(path: str | Path) -> np.ndarray:
    """Binary ground truth as uint8 in {0, 1}."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    return (array > 0).astype(np.uint8)


def load_fov(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    return array > 0


# --------------------------------------------------------------- preprocessing
def _select_channels(rgb: np.ndarray, mode: str) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if mode == "rgb":
        return arr
    if mode == "green":
        return arr[:, :, 1:2]
    if mode == "gray":
        gray = arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114
        return gray[:, :, None].astype(np.float32)
    raise DataError(f"unsupported preprocessing mode {mode!r}")


@dataclass
class PreprocessState:
    mode: str = "rgb"
    mean: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    std: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    z_low: list[float] = field(default_factory=lambda: [-3.0, -3.0, -3.0])
    z_high: list[float] = field(default_factory=lambda: [3.0, 3.0, 3.0])
    clahe_clip: float = 3.0
    clahe_tile: int = 16
    gamma: float = 1.5
    fit_ids: list[str] = field(default_factory=list)

    @property
    def channels(self) -> int:
        return len(self.mean)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode, "mean": list(self.mean), "std": list(self.std),
            "z_low": list(self.z_low), "z_high": list(self.z_high),
            "clahe_clip": float(self.clahe_clip), "clahe_tile": int(self.clahe_tile),
            "gamma": float(self.gamma), "fit_ids": list(self.fit_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PreprocessState":
        state = cls(**data)
        n = state.channels
        for name in ("mean", "std", "z_low", "z_high"):
            values = np.asarray(getattr(state, name), dtype=np.float64)
            if values.shape != (n,) or not np.isfinite(values).all():
                raise DataError(f"malformed preprocess state field {name!r}")
            setattr(state, name, [float(v) for v in values])
        if any(s <= 0 for s in state.std) or any(high <= low for low, high in zip(state.z_low, state.z_high)):
            raise DataError("preprocess state has non-positive std or empty clip range")
        return state


def fit_preprocessor(
    index: DatasetIndex, ids: list[str], *, mode: str = "rgb",
    clahe_clip: float = 3.0, clahe_tile: int = 16, gamma: float = 1.5,
) -> PreprocessState:
    """Fit normalisation statistics on the given training images only.

    Only pixels inside the FOV count.  Statistics are per channel: mean, std,
    and z-score clip bounds (observed min / max).
    """
    if not ids:
        raise DataError("fit_preprocessor needs at least one training image")
    n_ch = 3 if mode == "rgb" else 1
    total = np.zeros(n_ch, np.float64)
    total_sq = np.zeros(n_ch, np.float64)
    count = np.zeros(n_ch, np.float64)
    vmin = np.full(n_ch, np.inf)
    vmax = np.full(n_ch, -np.inf)
    for sid in ids:
        sample = index.get(sid)
        rgb = load_rgb(sample.image)
        fov = load_fov(sample.fov)
        if fov is None:
            fov = np.ones(rgb.shape[:2], dtype=bool)
        if fov.shape != rgb.shape[:2]:
            raise DataError(f"FOV shape mismatch for {sid}")
        channels = _select_channels(rgb, mode)
        for c in range(n_ch):
            values = channels[:, :, c][fov].astype(np.float64)
            if values.size == 0:
                raise DataError(f"empty FOV in {sid}")
            total[c] += values.sum()
            total_sq[c] += float(np.square(values).sum())
            count[c] += values.size
            vmin[c] = min(vmin[c], float(values.min()))
            vmax[c] = max(vmax[c], float(values.max()))
    mean = total / count
    var = np.maximum(total_sq / count - mean ** 2, 0.0)
    std = np.sqrt(var)
    std = np.where(std < np.finfo(np.float32).eps, 1.0, std)
    z_low = (vmin - mean) / std
    z_high = (vmax - mean) / std
    empty = (z_high - z_low) < np.finfo(np.float32).eps
    z_low = np.where(empty, z_low - 0.5, z_low)
    z_high = np.where(empty, z_high + 0.5, z_high)
    return PreprocessState(
        mode=mode, mean=mean.tolist(), std=std.tolist(),
        z_low=z_low.tolist(), z_high=z_high.tolist(),
        clahe_clip=clahe_clip, clahe_tile=clahe_tile, gamma=gamma, fit_ids=list(ids),
    )


def apply_preprocessor(rgb: np.ndarray, state: PreprocessState) -> np.ndarray:
    """Apply a fitted state to one RGB uint8 image -> float32 [C, H, W] in [0, 1]."""
    channels = _select_channels(rgb, state.mode)
    n_ch = channels.shape[2]
    if n_ch != state.channels:
        raise DataError("preprocess state channel count does not match image")
    clahe = cv2.createCLAHE(clipLimit=float(state.clahe_clip),
                            tileGridSize=(int(state.clahe_tile), int(state.clahe_tile)))
    lut = np.array([((v / 255.0) ** (1.0 / float(state.gamma))) * 255.0 for v in range(256)], dtype=np.uint8)
    out = np.empty(channels.shape[:2] + (n_ch,), dtype=np.float32)
    for c in range(n_ch):
        scaled = (channels[:, :, c] - state.mean[c]) / state.std[c]
        scaled = (scaled - state.z_low[c]) * (255.0 / (state.z_high[c] - state.z_low[c]))
        u8 = np.clip(scaled, 0, 255).astype(np.uint8)
        out[:, :, c] = cv2.LUT(clahe.apply(u8), lut).astype(np.float32)
    out /= 255.0
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def load_eval_sample(sample: Sample, state: PreprocessState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and preprocess one full image -> (image [C,H,W], mask [H,W], fov [H,W])."""
    rgb = load_rgb(sample.image)
    mask = load_mask(sample.mask)
    fov = load_fov(sample.fov)
    if fov is None:
        fov = np.ones(mask.shape, dtype=bool)
    if rgb.shape[:2] != mask.shape or fov.shape != mask.shape:
        raise DataError(f"shape mismatch for {sample.id}: image {rgb.shape[:2]}, mask {mask.shape}, fov {fov.shape}")
    return apply_preprocessor(rgb, state), mask, fov


# ------------------------------------------------------------ patch sampling
@dataclass(frozen=True)
class PatchCoord:
    image_index: int
    y: int
    x: int
    centered_on_foreground: bool = False


class PatchSampler:
    """Reproducible patch coordinates: identical for a given (seed, epoch)."""

    def __init__(self, fovs: list[np.ndarray], masks: list[np.ndarray], patch_size: int,
                 foreground_fraction: float = 0.0, seed: int = 0):
        if len(fovs) != len(masks):
            raise DataError("fovs and masks must have the same length")
        if not fovs:
            raise DataError("empty patch sampler")
        self.fovs = [np.asarray(f, dtype=bool) for f in fovs]
        self.masks = [np.asarray(m, dtype=bool) > 0 for m in masks]
        self.patch_size = int(patch_size)
        self.foreground_fraction = float(foreground_fraction)
        self.seed = int(seed)
        self.shapes = [f.shape for f in self.fovs]
        for h, w in self.shapes:
            if h < self.patch_size or w < self.patch_size:
                raise DataError(f"image {h}x{w} is smaller than patch {self.patch_size}")

    @staticmethod
    def _pick(rng: np.random.Generator, mask: np.ndarray) -> tuple[int, int] | None:
        h, w = mask.shape
        for _ in range(100):
            y = int(rng.integers(h))
            x = int(rng.integers(w))
            if mask[y, x]:
                return y, x
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return None
        k = int(rng.integers(len(ys)))
        return int(ys[k]), int(xs[k])

    def sample(self, n: int, epoch: int) -> list[PatchCoord]:
        if n < 1:
            raise DataError("n must be positive")
        rng = np.random.default_rng([self.seed, int(epoch), 0x5EED])
        out: list[PatchCoord] = []
        p = self.patch_size
        for _ in range(n):
            i = int(rng.integers(len(self.fovs)))
            want_fg = self.foreground_fraction > 0 and float(rng.random()) < self.foreground_fraction
            point = self._pick(rng, self.masks[i] if want_fg else self.fovs[i])
            if point is None:
                point = self._pick(rng, self.fovs[i])
                want_fg = False
            if point is None:
                raise DataError("FOV mask contains no valid pixel")
            cy, cx = point
            h, w = self.shapes[i]
            y = int(min(max(cy - p // 2, 0), h - p))
            x = int(min(max(cx - p // 2, 0), w - p))
            out.append(PatchCoord(i, y, x, centered_on_foreground=want_fg))
        return out


# -------------------------------------------------------------- torch datasets
def preload_arrays(index: DatasetIndex, ids: list[str], state: PreprocessState,
                   limit_bytes: int = 2_000_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess train images into memory arrays: images [N,C,H,W], masks [N,H,W]."""
    if not ids:
        raise DataError("preload needs at least one image")
    shapes = []
    for sid in ids:
        sample = index.get(sid)
        with Image.open(sample.image) as im:
            shapes.append((im.height, im.width))
    if len(set(shapes)) != 1:
        raise DataError(f"{index.name}: training images have mixed sizes {sorted(set(shapes))}")
    h, w = shapes[0]
    n = len(ids)
    need = n * (state.channels * h * w * 4 + h * w)
    if need > limit_bytes:
        raise DataError(f"preloading {n} images needs {need / 1e9:.1f} GB (> limit {limit_bytes / 1e9:.1f} GB)")
    images = np.empty((n, state.channels, h, w), dtype=np.float32)
    masks = np.empty((n, h, w), dtype=np.uint8)
    for i, sid in enumerate(ids):
        sample = index.get(sid)
        rgb = load_rgb(sample.image)
        mask = load_mask(sample.mask)
        if rgb.shape[:2] != (h, w) or mask.shape != (h, w):
            raise DataError(f"shape mismatch for {sid}")
        images[i] = apply_preprocessor(rgb, state)
        masks[i] = mask
    return images, masks


class PatchDataset(Dataset):
    """Yields augmented (image [C,p,p] float32, mask [1,p,p] float32) pairs.

    Augmentation randomness is derived from (seed, epoch, index), so a run is
    reproducible and a resumed run sees the same epoch stream.
    """

    def __init__(self, images: np.ndarray, masks: np.ndarray, coords: list[PatchCoord],
                 patch_size: int, *, augment: bool, seed: int, epoch: int):
        self.images = images
        self.masks = masks
        self.coords = coords
        self.patch_size = int(patch_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int):
        coord = self.coords[index]
        p = self.patch_size
        y, x = coord.y, coord.x
        image = self.images[coord.image_index, :, y:y + p, x:x + p].copy()
        mask = self.masks[coord.image_index, y:y + p, x:x + p].copy()
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            turns = int(rng.integers(0, 4))
            if turns:
                image = np.rot90(image, turns, axes=(1, 2))
                mask = np.rot90(mask, turns)
            if rng.random() < 0.5:
                image = image[:, :, ::-1]
                mask = mask[:, ::-1]
            if rng.random() < 0.5:
                image = image[:, ::-1, :]
                mask = mask[::-1, :]
        image = np.ascontiguousarray(image, dtype=np.float32)
        mask = np.ascontiguousarray(mask, dtype=np.float32)[None]
        return torch.from_numpy(image), torch.from_numpy(mask)
