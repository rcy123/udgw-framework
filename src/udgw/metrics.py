"""Per-image metrics with explicit, documented definitions.

All functions take a 2-D probability map (or binary mask), a 2-D ground-truth
mask and an optional FOV mask.  Pixels outside the FOV never count.

Definitions that differ from naive implementations (kept deliberately, because
the project's earlier numbers were ambiguous here):

* ``f1/se/sp/precision/acc/iou_*/miou`` are computed inside the FOV only.
* ``auc_roc`` is ``sklearn.metrics.roc_auc_score`` on FOV pixels.
* ``auc_pr`` is the trapezoidal area under the precision-recall curve
  (the convention used by the legacy ``Evaluate`` class).
* ``cl_dice`` is the clDice of Shit et al. (2021) computed with binary
  skeletons on 2-D masks restricted to the FOV.
* ``hd95`` is **surface-based**: distances are measured between boundary
  pixels (4-connectivity erosion), each direction's 95th percentile is taken,
  and the larger of the two is returned.  This matches the standard/MONAI
  convention; the legacy ``hausdorff95`` (95th percentile over *all*
  foreground pixels) is NOT comparable and must not be mixed with it.
* vessel calibers are estimated per GT pixel from the nearest skeleton pixel's
  inscribed radius: ``caliber = 2 * r - 1`` (exact for odd widths, one pixel
  less for even widths).  Layers: thin <= 3 px, mid (3, 6], thick > 6 px.
* layer dice: predictions are restricted to a 2-pixel dilation of the layer,
  then ``dice = 2|P_region & G_layer| / (|P_region| + |G_layer|)`` and
  ``recall = |P & G_layer| / |G_layer|``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, generate_binary_structure, label
from skimage.morphology import skeletonize
from sklearn.metrics import auc as _trapezoid_auc
from sklearn.metrics import precision_recall_curve, roc_auc_score

METRIC_KEYS = [
    "f1", "se", "sp", "precision", "acc", "iou_vessel", "miou", "auc_roc", "auc_pr",
    "cl_dice", "hd95", "cc_error", "cc_pred", "cc_gt",
    "thin_recall", "thin_dice", "thin_n", "mid_recall", "mid_dice", "mid_n",
    "thick_recall", "thick_dice", "thick_n",
]

_NAN = float("nan")


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else _NAN


def _prep(prob, gt, fov, threshold: float = 0.5):
    prob = np.asarray(prob, dtype=np.float64)
    gt_arr = np.asarray(gt) > 0
    if prob.shape != gt_arr.shape:
        raise ValueError(f"prob shape {prob.shape} != gt shape {gt_arr.shape}")
    if prob.ndim != 2:
        raise ValueError(f"expected 2-D arrays, got {prob.ndim}-D")
    if fov is None:
        fov_arr = np.ones(gt_arr.shape, dtype=bool)
    else:
        fov_arr = np.asarray(fov) > 0
        if fov_arr.shape != gt_arr.shape:
            raise ValueError(f"fov shape {fov_arr.shape} != gt shape {gt_arr.shape}")
    gt_in = gt_arr & fov_arr
    pred = (prob >= threshold) & fov_arr
    return prob, gt_in, fov_arr, pred


def confusion(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> tuple[int, int, int, int]:
    """tp, fp, fn, tn restricted to the FOV."""
    tp = int(np.count_nonzero(pred & gt & fov))
    fp = int(np.count_nonzero(pred & ~gt & fov))
    fn = int(np.count_nonzero(~pred & gt & fov))
    tn = int(np.count_nonzero(~pred & ~gt & fov))
    return tp, fp, fn, tn


def pixel_metrics(prob, gt, fov=None, threshold: float = 0.5) -> dict:
    _, g, f, p = _prep(prob, gt, fov, threshold)
    tp, fp, fn, tn = confusion(p, g, f)
    iou_v = _ratio(tp, tp + fp + fn)
    iou_b = _ratio(tn, tn + fp + fn)
    miou = float(np.mean([iou_v, iou_b])) if not (math.isnan(iou_v) or math.isnan(iou_b)) else _NAN
    return {
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "se": _ratio(tp, tp + fn),
        "sp": _ratio(tn, tn + fp),
        "precision": 0.0 if (tp + fp) == 0 else tp / (tp + fp),
        "acc": _ratio(tp + tn, tp + fp + fn + tn),
        "iou_vessel": iou_v,
        "miou": miou,
    }


def auc_metrics(prob, gt, fov=None) -> dict:
    prob, g, f, _ = _prep(prob, gt, fov)
    y = g[f].astype(np.uint8)
    s = prob[f]
    if y.size == 0 or y.min() == y.max():
        return {"auc_roc": _NAN, "auc_pr": _NAN}
    roc = float(roc_auc_score(y, s))
    precision, recall, _ = precision_recall_curve(y, s)
    pr_auc = float(_trapezoid_auc(recall[::-1], precision[::-1]))
    return {"auc_roc": roc, "auc_pr": pr_auc}


def cl_dice(prob, gt, fov=None, threshold: float = 0.5) -> float:
    """2-D clDice (topology-preserving Dice) inside the FOV."""
    _, g, f, p = _prep(prob, gt, fov, threshold)
    if not f.any():
        return _NAN
    if not g.any() and not p.any():
        return 1.0
    if not g.any() or not p.any():
        return 0.0
    skel_gt = skeletonize(g)
    skel_pred = skeletonize(p)
    if skel_gt.any():
        tprec = float(np.count_nonzero(skel_gt & p)) / float(np.count_nonzero(skel_gt))
    else:
        tprec = 1.0 if not skel_pred.any() else 0.0
    if skel_pred.any():
        tsens = float(np.count_nonzero(skel_pred & g)) / float(np.count_nonzero(skel_pred))
    else:
        tsens = 0.0
    if tprec + tsens == 0:
        return 0.0
    return float(2.0 * tprec * tsens / (tprec + tsens))


def connected_components_error(prob, gt, fov=None, threshold: float = 0.5) -> dict:
    """Absolute difference in 4-connected foreground component counts (Betti-0 proxy)."""
    _, g, f, p = _prep(prob, gt, fov, threshold)
    _, n_pred = label(p)
    _, n_gt = label(g)
    return {"cc_error": float(abs(int(n_pred) - int(n_gt))), "cc_pred": int(n_pred), "cc_gt": int(n_gt)}


def boundary(mask: np.ndarray) -> np.ndarray:
    """Inner boundary of a binary mask (4-connectivity erosion)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    structure = generate_binary_structure(mask.ndim, 1)
    return mask & ~binary_erosion(mask, structure=structure, border_value=0)


def surface_hd95(prob, gt, fov=None, threshold: float = 0.5, percentile: float = 95.0) -> float:
    """Surface-based symmetric HD95 in pixels; NaN if exactly one mask is empty."""
    _, g, f, p = _prep(prob, gt, fov, threshold)
    if not f.any():
        return _NAN
    if not g.any() and not p.any():
        return 0.0
    if not g.any() or not p.any():
        return _NAN
    bp, bg = boundary(p), boundary(g)
    dist_to_g = distance_transform_edt(~bg)
    dist_to_p = distance_transform_edt(~bp)
    hd_pg = float(np.percentile(dist_to_g[bp], percentile))
    hd_gp = float(np.percentile(dist_to_p[bg], percentile))
    return max(hd_pg, hd_gp)


def vessel_caliber(gt_mask, fov=None) -> np.ndarray:
    """Per-pixel estimated vessel caliber (px) on GT vessel pixels, 0 elsewhere."""
    gt = np.asarray(gt_mask) > 0
    if fov is not None:
        gt = gt & (np.asarray(fov) > 0)
    out = np.zeros(gt.shape, dtype=np.float32)
    if not gt.any():
        return out
    edt = distance_transform_edt(gt)
    skel = skeletonize(gt)
    if not skel.any():
        skel = gt
    radius = np.where(skel, edt, 0.0).astype(np.float32)
    indices = distance_transform_edt(~skel, return_distances=False, return_indices=True)
    nearest_radius = radius[indices[0], indices[1]]
    caliber = 2.0 * nearest_radius - 1.0
    out[gt] = np.maximum(caliber[gt], 1.0)
    return out


def vessel_scale_metrics(prob, gt, fov=None, threshold: float = 0.5, *,
                         thin_max: float = 3.0, mid_max: float = 6.0, region_dilate: int = 2) -> dict:
    """Recall / Dice per caliber layer (thin <=3 px, mid 3-6 px, thick >6 px)."""
    _, g, f, p = _prep(prob, gt, fov, threshold)
    caliber = vessel_caliber(g, f)
    layers = {
        "thin": g & (caliber > 0) & (caliber <= thin_max),
        "mid": g & (caliber > thin_max) & (caliber <= mid_max),
        "thick": g & (caliber > mid_max),
    }
    out: dict = {}
    for name, layer in layers.items():
        n = int(layer.sum())
        out[f"{name}_n"] = n
        if n == 0:
            out[f"{name}_recall"] = _NAN
            out[f"{name}_dice"] = _NAN
            continue
        region = binary_dilation(layer, iterations=region_dilate)
        pred_region = p & region
        inter = int(np.count_nonzero(pred_region & layer))
        out[f"{name}_recall"] = float(np.count_nonzero(p & layer)) / float(n)
        out[f"{name}_dice"] = float(2 * inter) / float(int(pred_region.sum()) + n)
    return out


def evaluate_image(prob, gt, fov=None, threshold: float = 0.5) -> dict:
    """All per-image metrics keyed exactly as in ``METRIC_KEYS``."""
    result = {}
    result.update(pixel_metrics(prob, gt, fov, threshold))
    result.update(auc_metrics(prob, gt, fov))
    result["cl_dice"] = cl_dice(prob, gt, fov, threshold)
    result.update(connected_components_error(prob, gt, fov, threshold))
    result["hd95"] = surface_hd95(prob, gt, fov, threshold)
    result.update(vessel_scale_metrics(prob, gt, fov, threshold))
    return {k: result[k] for k in METRIC_KEYS}


def summarize(rows: list[dict], keys: list[str] | None = None) -> dict:
    """Mean / sample SD / n over per-image rows, ignoring NaN."""
    if keys is None:
        keys = [k for k in METRIC_KEYS if rows and k in rows[0]]
    out = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows if isinstance(row.get(key), (int, float))], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            out[key] = {"mean": _NAN, "sd": _NAN, "n": 0}
        else:
            out[key] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "n": int(values.size),
            }
    return out
