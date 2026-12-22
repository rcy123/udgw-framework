"""Sliding-window inference: the single path used by validation and test."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit


def _pad_for_tiling(image: np.ndarray, patch: int, stride: int) -> tuple[np.ndarray, int, int]:
    c, h, w = image.shape
    ph = max(h, patch)
    pw = max(w, patch)
    ph += (stride - (ph - patch) % stride) % stride
    pw += (stride - (pw - patch) % stride) % stride
    padded = np.pad(image, ((0, 0), (0, ph - h), (0, pw - w)), mode="constant")
    return padded, ph, pw


def _tile_coords(ph: int, pw: int, patch: int, stride: int) -> list[tuple[int, int]]:
    ys = range(0, ph - patch + 1, stride)
    xs = range(0, pw - patch + 1, stride)
    return [(y, x) for y in ys for x in xs]


@torch.no_grad()
def sliding_window_predict(model: torch.nn.Module, image, *, patch_size: int = 128, stride: int = 64,
                           device="cpu", batch_size: int = 16, amp: bool = False) -> np.ndarray:
    """Predict a probability map for one full image.

    ``image`` is a float32 array [C, H, W] (already preprocessed).  Overlapping
    tiles are averaged uniformly; padding is constant zero and cropped away at
    the end.  Returns float32 [H, W] probabilities.
    """
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError(f"expected [C,H,W] image, got {image.shape}")
    c, h, w = image.shape
    padded, ph, pw = _pad_for_tiling(image, patch_size, stride)
    coords = _tile_coords(ph, pw, patch_size, stride)
    accum = np.zeros((ph, pw), dtype=np.float64)
    counts = np.zeros((ph, pw), dtype=np.float64)
    dev = torch.device(device)
    use_amp = bool(amp) and dev.type == "cuda"

    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        batch = np.stack([padded[:, y:y + patch_size, x:x + patch_size] for y, x in chunk]).astype(np.float32)
        tensor = torch.from_numpy(batch).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(tensor)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        logits = logits.float().cpu().numpy()[:, 0]
        if logits.shape[1:] != (patch_size, patch_size):
            raise ValueError(f"model output {logits.shape[1:]} != patch {(patch_size, patch_size)}")
        probs = expit(logits)
        for i, (y, x) in enumerate(chunk):
            accum[y:y + patch_size, x:x + patch_size] += probs[i]
            counts[y:y + patch_size, x:x + patch_size] += 1.0
    out = accum / counts
    return out[:h, :w].astype(np.float32)
