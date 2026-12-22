"""Stage-1 experiment 1.1: frequency-band / vessel-caliber association (zero training).

Question: do wavelet bands respond differently across vessel calibers?
If they did not, the premise behind caliber-aware band reasoning (direction 3)
would lack support.

Two complementary views, both image-level (official training images only, green
channel, no model, no test split):

  A. WFAM kernel family: one-level orthonormal Haar DWT (LL / LH / HL / HH),
     each sub-band inverse-transformed alone to full resolution and squared.
     For each layer (thin <=3 px, 3<mid<=6 px, thick >6 px, background) we
     report the *relative* band response = mean band energy in the layer /
     mean band energy over the FOV (so brightness scale is removed per band),
     the thin/thick ratio, and thin-vs-thick separability (AUC).
  B. Multi-scale view: three-level Haar detail energy E_l (l = 1, 2, 3) and a
     per-pixel scale centroid  c = sum(l * E_l) / sum(E_l).  Layer profiles,
     thin-vs-thick AUC of c, and within-image Spearman rho(caliber, c).

Statistics per dataset: mean +- SD over images and paired Wilcoxon on per-image
layer means (``udgw.stats.paired_test``).

Scope: input-level diagnostic on the green channel; WFAM transforms learned
feature maps.  Not a substitute for the trained component ablation (1.2).

Usage:
  python tools/wavelet_caliber_analysis.py --data-root <dataset> [--out json] [--md report.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.data import discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.metrics import vessel_caliber  # noqa: E402
from udgw.stats import paired_test  # noqa: E402

BANDS = ("LL", "LH", "HL", "HH")
LAYERS = ("thin", "mid", "thick", "bg")
DATASETS = ("DRIVE", "CHASEDB1", "STARE")
LEVELS = (1, 2, 3)


# ------------------------------------------------------------------ transforms
def _haar_step(img: np.ndarray):
    """One orthonormal Haar level with WFAM's filter bank (LL, LH, HL, HH)."""
    h, w = img.shape
    ph, pw = h % 2, w % 2
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw)), mode="reflect")
    a, b = img[0::2, 0::2], img[0::2, 1::2]
    c, d = img[1::2, 0::2], img[1::2, 1::2]
    return (
        (a + b + c + d) * 0.5,
        (a - b + c - d) * 0.5,
        (a + b - c - d) * 0.5,
        (a - b - c + d) * 0.5,
    )


def haar_band_responses(green: np.ndarray) -> dict[str, np.ndarray]:
    """Sub-band responses back at full resolution (inverse transform of one band)."""
    h, w = green.shape
    ll, lh, hl, hh = _haar_step(green.astype(np.float32))

    def expand(sub, pattern):
        out = np.empty((sub.shape[0] * 2, sub.shape[1] * 2), dtype=np.float32)
        out[0::2, 0::2] = sub * (pattern[0] * 0.5)
        out[0::2, 1::2] = sub * (pattern[1] * 0.5)
        out[1::2, 0::2] = sub * (pattern[2] * 0.5)
        out[1::2, 1::2] = sub * (pattern[3] * 0.5)
        return out[:h, :w]

    return {
        "LL": expand(ll, (1, 1, 1, 1)),
        "LH": expand(lh, (1, -1, 1, -1)),
        "HL": expand(hl, (1, 1, -1, -1)),
        "HH": expand(hh, (1, -1, -1, 1)),
    }


def haat_detail_energies(green: np.ndarray, levels: int = 3) -> dict[int, np.ndarray]:
    """Detail energy maps at levels 1..levels (half-res grids); LL reused as next input."""
    cur = green.astype(np.float32)
    out = {}
    for level in range(1, levels + 1):
        ll, lh, hl, hh = _haar_step(cur)
        out[level] = lh * lh + hl * hl + hh * hh
        cur = ll
    return out


def _upsample_to_full(energy: np.ndarray, factor: int, shape) -> np.ndarray:
    full = np.kron(energy, np.ones((factor, factor), dtype=np.float32))
    return full[:shape[0], :shape[1]]


def layer_masks(caliber: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> dict[str, np.ndarray]:
    vessel = (gt > 0) & fov
    return {
        "thin": vessel & (caliber <= 3.0),
        "mid": vessel & (caliber > 3.0) & (caliber <= 6.0),
        "thick": vessel & (caliber > 6.0),
        "bg": fov & ~vessel,
    }


def _relative(values: np.ndarray, mask: np.ndarray, mean_fov: float) -> float | None:
    return float(values[mask].mean() / mean_fov) if mask.any() and mean_fov > 0 else None


def analyse_image(sample, *, max_pixels: int = 20000) -> dict:
    rgb = load_rgb(sample.image)
    gt = load_mask(sample.mask)
    fov = load_fov(sample.fov)
    if fov is None:
        fov = np.ones(gt.shape, dtype=bool)
    green = rgb[:, :, 1].astype(np.float32) / 255.0
    green = (green - green[fov].mean()) / (green[fov].std() + 1e-6)
    caliber = vessel_caliber(gt, fov)
    masks = layer_masks(caliber, gt, fov)

    rec: dict = {"image_id": sample.id, "n": {k: int(m.sum()) for k, m in masks.items()}}

    # A. one-level sub-band responses (energy = response^2)
    bands = haar_band_responses(green)
    rec["bands"] = {}
    for band in BANDS:
        energy = bands[band] ** 2
        mean_fov = float(energy[fov].mean()) + 1e-12
        rec["bands"][band] = {
            "relative": {k: _relative(energy, masks[k], mean_fov) for k in LAYERS},
        }

    # B. multi-level detail energies and per-pixel scale centroid
    details = haat_detail_energies(green, levels=max(LEVELS))
    shape = gt.shape
    full = {lvl: _upsample_to_full(details[lvl], 2 ** lvl, shape) for lvl in LEVELS}
    rec["levels_relative"] = {}
    layer_level_profile = {k: {} for k in LAYERS}
    for lvl in LEVELS:
        energy = full[lvl]
        mean_fov = float(energy[fov].mean()) + 1e-12
        rel = {k: _relative(energy, masks[k], mean_fov) for k in LAYERS}
        rec["levels_relative"][str(lvl)] = rel
        for k in LAYERS:
            if rel[k] is not None:
                layer_level_profile[k][lvl] = rel[k]
    rec["layer_level_profile"] = {
        k: ({str(lvl): layer_level_profile[k][lvl] / sum(layer_level_profile[k].values())
             for lvl in sorted(layer_level_profile[k])} if layer_level_profile[k] else {})
        for k in LAYERS
    }
    denom = sum(full.values()) + 1e-12
    centroid = sum(lvl * full[lvl] for lvl in LEVELS) / denom
    rec["centroid"] = {"relative": {k: _relative(centroid, masks[k], float(centroid[fov].mean()) + 1e-12)
                                    for k in LAYERS}}

    # per-image separability thin vs thick
    rng = np.random.default_rng(0)

    def subsample(idx):
        if idx.size > max_pixels:
            idx = np.sort(rng.choice(idx, size=max_pixels, replace=False))
        return idx

    thin_idx = subsample(np.flatnonzero(masks["thin"]))
    thick_idx = subsample(np.flatnonzero(masks["thick"]))
    vessel_idx = subsample(np.flatnonzero(masks["thin"] | masks["mid"] | masks["thick"]))
    rec["separability"] = {"n_thin": int(thin_idx.size), "n_thick": int(thick_idx.size)}
    if thin_idx.size and thick_idx.size:
        both = np.concatenate([thin_idx, thick_idx])
        labels = np.concatenate([np.ones(thin_idx.size, np.int8), np.zeros(thick_idx.size, np.int8)])
        rec["separability"]["auc_by_band"] = {
            b: float(roc_auc_score(labels, (bands[b] ** 2).ravel()[both])) for b in BANDS
        }
        rec["separability"]["auc_centroid"] = float(roc_auc_score(labels, centroid.ravel()[both]))
    else:
        rec["separability"]["auc_by_band"] = None
        rec["separability"]["auc_centroid"] = None
    if vessel_idx.size:
        rho = spearmanr(caliber.ravel()[vessel_idx], centroid.ravel()[vessel_idx]).statistic
        rec["separability"]["spearman_caliber_centroid"] = float(rho) if np.isfinite(rho) else None
    else:
        rec["separability"]["spearman_caliber_centroid"] = None
    return rec


# ---------------------------------------------------------------- aggregation
def _mean_sd(values) -> dict:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"mean": None, "sd": None, "n": 0}
    arr = np.asarray(vals, float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0, "n": int(arr.size)}


def _fmt(item: dict, digits: int = 3) -> str:
    if not item or item["mean"] is None:
        return "n/a"
    return f"{item['mean']:.{digits}f}±{item['sd']:.{digits}f}"


def aggregate(records: list[dict]) -> dict:
    agg: dict = {"n_images": len(records), "bands": {}, "levels": {}, "profile": {}, "centroid": {}, "separability": {}}
    for band in BANDS:
        agg["bands"][band] = {k: _mean_sd([r["bands"][band]["relative"][k] for r in records]) for k in LAYERS}
        ratios = [r["bands"][band]["relative"]["thin"] / r["bands"][band]["relative"]["thick"]
                  for r in records if r["bands"][band]["relative"]["thin"] and r["bands"][band]["relative"]["thick"]]
        agg["bands"][band]["thin_thick_ratio"] = _mean_sd(ratios)
    for lvl in LEVELS:
        agg["levels"][str(lvl)] = {k: _mean_sd([r["levels_relative"][str(lvl)][k] for r in records]) for k in LAYERS}
    for layer in LAYERS:
        agg["profile"][layer] = {str(lvl): _mean_sd([r["layer_level_profile"][layer].get(str(lvl)) for r in records])
                                 for lvl in LEVELS}
    agg["centroid"] = {k: _mean_sd([r["centroid"]["relative"][k] for r in records]) for k in LAYERS}
    agg["separability"]["auc_by_band"] = {b: _mean_sd([r["separability"]["auc_by_band"][b] for r in records
                                                        if r["separability"]["auc_by_band"]]) for b in BANDS}
    agg["separability"]["auc_centroid"] = _mean_sd([r["separability"]["auc_centroid"] for r in records])
    agg["separability"]["spearman_caliber_centroid"] = _mean_sd(
        [r["separability"]["spearman_caliber_centroid"] for r in records])

    # paired per-image tests: thin vs thick relative response
    for band in BANDS:
        a = [r["bands"][band]["relative"]["thin"] for r in records]
        b = [r["bands"][band]["relative"]["thick"] for r in records]
        if all(v is not None for v in a) and all(v is not None for v in b):
            agg["bands"][band]["paired_thin_vs_thick"] = paired_test(a, b)
    a = [r["centroid"]["relative"]["thin"] for r in records]
    b = [r["centroid"]["relative"]["thick"] for r in records]
    if all(v is not None for v in a) and all(v is not None for v in b):
        agg["centroid"]["paired_thin_vs_thick"] = paired_test(a, b)
    return agg


def build_markdown(per_dataset: dict[str, dict]) -> str:
    lines = ["# 1.1 频带—管径关联分析（零训练；Haar，输入绿通道）\n",
             "数据：三个数据集的官方训练分区（DRIVE 20 / CHASEDB1 20 / STARE 16，未使用任何测试图）；"
             "管径由 GT 距离变换骨架传播估计（thin ≤3 px，3<mid≤6 px，thick >6 px）。\n",
             "## A. 单层 Haar 子带相对响应（层内平均带能量 / 全 FOV 平均带能量）\n",
             "| 数据集 | 子带 | thin | mid | thick | bg | thin/thick | AUC(thin vs thick) |",
             "|---|---|---|---|---|---|---|---|"]
    for dataset, agg in per_dataset.items():
        for band in BANDS:
            item = agg["bands"][band]
            ratio = item["thin_thick_ratio"]["mean"]
            lines.append(
                f"| {dataset} | {band} | {_fmt(item['thin'])} | {_fmt(item['mid'])} | {_fmt(item['thick'])} | "
                f"{_fmt(item['bg'])} | {'n/a' if ratio is None else f'{ratio:.2f}'} | "
                f"{_fmt(agg['separability']['auc_by_band'][band])} |")
    lines += ["", "## B. 多尺度细节能量（3 层 Haar）与尺度质心\n",
              "| 数据集 | 层 | L1 | L2 | L3 | 尺度质心 | AUC(尺度质心: thin vs thick) | rho(管径, 尺度质心) |",
              "|---|---|---|---|---|---|---|---|"]
    for dataset, agg in per_dataset.items():
        for layer in LAYERS:
            prof = agg["profile"][layer]
            lines.append(
                f"| {dataset} | {layer} | {_fmt(prof['1'])} | {_fmt(prof['2'])} | {_fmt(prof['3'])} | "
                f"{_fmt(agg['centroid'][layer])} | {_fmt(agg['separability']['auc_centroid'])} | "
                f"{_fmt(agg['separability']['spearman_caliber_centroid'])} |")
    lines += ["", "注：相对响应 = 层内平均能量 / 全 FOV 平均能量；AUC<0.5 表示 thick 的取值更大。"
              "多尺度能量为各层细节子带（LH+HL+HH）平方和，逐级上采样对齐。\n",
              "## C. 配对检验（逐图，thin vs thick）\n",
              "| 数据集 | 指标 | mean diff (thin−thick) | n | p | 效应量 |",
              "|---|---|---|---|---|---|"]
    for dataset, agg in per_dataset.items():
        for band in BANDS:
            test = agg["bands"][band].get("paired_thin_vs_thick")
            if test:
                lines.append(f"| {dataset} | {band} 相对响应 | {test['mean_diff']:+.4f} | {test['n']} | "
                             f"{test['p_value']:.2e} | {test['effect_size']:+.2f} |")
        test = agg["centroid"].get("paired_thin_vs_thick")
        if test:
            lines.append(f"| {dataset} | 尺度质心 | {test['mean_diff']:+.4f} | {test['n']} | "
                         f"{test['p_value']:.2e} | {test['effect_size']:+.2f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--max-pixels", type=int, default=20000)
    args = ap.parse_args(argv)

    records: list[dict] = []
    per_dataset: dict[str, dict] = {}
    for dataset in DATASETS:
        index = discover(args.data_root, dataset)
        official = set(index.official_test_ids)
        train_ids = [s.id for s in index.samples if s.id not in official]
        recs = []
        for sid in train_ids:
            rec = analyse_image(index.get(sid), max_pixels=args.max_pixels)
            rec["dataset"] = dataset
            recs.append(rec)
        records.extend(recs)
        per_dataset[dataset] = aggregate(recs)

    result = {"experiment": "1.1 band-caliber association (zero training)",
              "data": "official training partitions only", "per_dataset": per_dataset, "records": records}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = build_markdown(per_dataset)
    print(md)
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
