"""Stage-0 metric verification (experiment 0.2).

Cross-checks the new ``udgw`` metric implementations against independent
references on saved full-image probability maps:

1. pixel metrics + AUC_ROC / AUC_PR  vs the legacy ``VesselSeg-Pytorch/lib.metrics.Evaluate``
2. clDice                             vs the legacy ``lib.metrics.cl_dice`` (clDice paper formula)
3. surface HD95                       vs MONAI ``compute_hausdorff_distance(percentile=95, directed=False)``
4. legacy all-pixel ``hausdorff95``   reported for documentation only (definition differs)

Usage
-----
python tools/verify_metrics.py \
    --npz local_explore/probs/A1_unet_drive_bce_s1__best_model__test.npz \
    --legacy-repo /path/to/VesselSeg-Pytorch-master \
    --monai-path /path/to/monai \
    [--threshold 0.5] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.metrics import evaluate_image  # noqa: E402

_PIXEL_PAIRS = {
    "auc_roc": "AUC_ROC", "auc_pr": "AUC_PR", "f1": "F1", "acc": "Acc",
    "miou": "mIoU", "iou_vessel": "IoU_vessel", "se": "SE", "sp": "SP", "precision": "PR",
}


def _load_npz(path: Path):
    data = np.load(path)
    probs, masks, fovs = data["probs"], data["masks"], data["fovs"]
    if probs.ndim == 4:
        probs, masks, fovs = probs[:, 0], masks[:, 0], fovs[:, 0]
    return probs.astype(np.float32), (masks > 0).astype(np.uint8), (fovs > 0).astype(np.uint8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--legacy-repo", required=True)
    parser.add_argument("--monai-path", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    probs, masks, fovs = _load_npz(Path(args.npz))
    n = probs.shape[0]
    t = args.threshold

    sys.path.insert(0, args.legacy_repo)
    from lib.metrics import Evaluate, cl_dice as legacy_cl_dice, hausdorff95 as legacy_hd95  # noqa: E402

    monai_hd = None
    if args.monai_path:
        sys.path.insert(0, args.monai_path)
        import torch  # noqa: E402
        from monai.metrics import compute_hausdorff_distance  # noqa: E402

        def monai_hd(prob, mask, fov):  # noqa: F811
            pred = ((prob >= t) & (fov > 0)).astype(np.float32)
            gt = ((mask > 0) & (fov > 0)).astype(np.float32)
            yp = torch.from_numpy(pred)[None, None]
            yg = torch.from_numpy(gt)[None, None]
            out = compute_hausdorff_distance(yp, yg, include_background=True, percentile=95, directed=False)
            return float(out.item())

    diffs = {key: [] for key in list(_PIXEL_PAIRS) + ["cl_dice", "hd95_vs_monai"]}
    legacy_hd_values, new_hd_values = [], []
    for i in range(n):
        prob, mask, fov = probs[i], masks[i], fovs[i]
        new = evaluate_image(prob, mask, fov, t)

        f = fov > 0
        y = mask[f].astype(np.uint8)
        s = prob[f].astype(np.float32)
        ev = Evaluate(threshold=t)
        ev.add_batch(y, s)
        old = ev.save_all_result(plot_curve=False)
        for new_key, old_key in _PIXEL_PAIRS.items():
            diffs[new_key].append(abs(float(new[new_key]) - float(old[old_key])))

        legacy_cld = legacy_cl_dice(np.where(f, prob, 0.0), np.where(f, mask, 0.0), threshold=t)
        diffs["cl_dice"].append(abs(float(new["cl_dice"]) - float(legacy_cld)))

        legacy_hd_values.append(float(legacy_hd95(np.where(f, prob, 0.0), np.where(f, mask, 0.0), threshold=t)))
        new_hd_values.append(float(new["hd95"]))
        if monai_hd is not None:
            diffs["hd95_vs_monai"].append(abs(float(new["hd95"]) - monai_hd(prob, mask, fov)))

    report: dict = {"npz": str(args.npz), "n_images": n, "threshold": t, "comparisons": {}}
    for key, values in diffs.items():
        if not values:
            continue
        vals = np.asarray(values, dtype=float)
        report["comparisons"][key] = {
            "max_abs_diff": float(np.nanmax(vals)), "mean_abs_diff": float(np.nanmean(vals)),
            "n": int(np.isfinite(vals).sum()),
        }
    report["hd95_surface_mean"] = float(np.nanmean(new_hd_values))
    report["hd95_legacy_allpixel_mean"] = float(np.nanmean(legacy_hd_values))
    report["hd95_surface_legacy_ratio"] = report["hd95_surface_mean"] / report["hd95_legacy_allpixel_mean"]

    print(f"images: {n}  threshold: {t}")
    print(f"{'comparison':16s} {'max|diff|':>12s} {'mean|diff|':>12s} {'n':>4s}")
    for key, item in report["comparisons"].items():
        print(f"{key:16s} {item['max_abs_diff']:12.3e} {item['mean_abs_diff']:12.3e} {item['n']:4d}")
    print(f"HD95 mean: surface-based {report['hd95_surface_mean']:.3f} px | legacy all-pixel "
          f"{report['hd95_legacy_allpixel_mean']:.3f} px | ratio {report['hd95_surface_legacy_ratio']:.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    ok = True
    for key in list(_PIXEL_PAIRS) + ["cl_dice"]:
        if key in report["comparisons"] and report["comparisons"][key]["max_abs_diff"] > 1e-6:
            ok = False
    if monai_hd is not None and "hd95_vs_monai" in report["comparisons"]:
        if not math.isfinite(report["comparisons"]["hd95_vs_monai"]["max_abs_diff"]) or \
                report["comparisons"]["hd95_vs_monai"]["max_abs_diff"] > 1e-2:
            ok = False
    print("RESULT:", "PASS" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
