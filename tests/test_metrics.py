import math

import numpy as np
import pytest

from udgw.metrics import (
    METRIC_KEYS, boundary, cl_dice, connected_components_error, evaluate_image,
    pixel_metrics, summarize, surface_hd95, vessel_caliber, vessel_scale_metrics,
)
from udgw.metrics import auc_metrics


def test_pixel_metrics_hand_computed():
    gt = np.zeros((4, 4), np.uint8)
    gt[0, 0] = 1
    gt[1, 1] = 1
    prob = np.array([
        [0.9, 0.1, 0.0, 0.0],
        [0.2, 0.8, 0.0, 0.0],
        [0.0, 0.0, 0.6, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    m = pixel_metrics(prob, gt, None, 0.5)
    assert m["f1"] == pytest.approx(4 / 5)
    assert m["se"] == pytest.approx(1.0)
    assert m["sp"] == pytest.approx(13 / 14)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["acc"] == pytest.approx(15 / 16)
    assert m["iou_vessel"] == pytest.approx(2 / 3)
    assert m["miou"] == pytest.approx((2 / 3 + 13 / 14) / 2)


def test_fov_excludes_pixels_from_every_metric():
    gt = np.zeros((4, 4), np.uint8)
    gt[0, 0] = 1
    gt[1, 1] = 1
    prob = np.zeros((4, 4))
    prob[0, 0] = 0.9
    prob[1, 1] = 0.9
    prob[2, 2] = 0.6  # false positive outside the FOV
    fov = np.ones((4, 4), bool)
    fov[2, 2] = False
    m = pixel_metrics(prob, gt, fov, 0.5)
    assert m["f1"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["miou"] == pytest.approx(1.0)


def test_auc_perfect_and_degenerate():
    gt = np.zeros((8, 8), np.uint8)
    gt[2:4, 1:7] = 1
    prob = np.where(gt > 0, 0.9, 0.1)
    aucs = auc_metrics(prob, gt, None)
    assert aucs["auc_roc"] == pytest.approx(1.0)
    assert aucs["auc_pr"] == pytest.approx(1.0)
    degenerate = auc_metrics(np.zeros((8, 8)), np.zeros((8, 8)), None)
    assert math.isnan(degenerate["auc_roc"]) and math.isnan(degenerate["auc_pr"])


def test_cl_dice_identical_zero_and_empty():
    gt = np.zeros((32, 32), np.uint8)
    gt[10, 4:28] = 1
    gt[4:28, 10] = 1
    assert cl_dice(gt, gt, None, 0.5) == pytest.approx(1.0)
    disjoint = np.zeros_like(gt)
    disjoint[26, 14:28] = 1
    assert cl_dice(disjoint, gt, None, 0.5) == pytest.approx(0.0)
    assert cl_dice(np.zeros_like(gt), gt, None, 0.5) == pytest.approx(0.0)


def test_surface_hd95_shift_and_identity():
    gt = np.zeros((32, 32), np.uint8)
    gt[10, 5:20] = 1
    pred = np.zeros_like(gt)
    pred[12, 5:20] = 1
    assert surface_hd95(pred, gt, None, 0.5) == pytest.approx(2.0)
    assert surface_hd95(gt, gt, None, 0.5) == pytest.approx(0.0)
    assert math.isnan(surface_hd95(np.zeros_like(gt), gt, None, 0.5))


def test_boundary_and_connected_components():
    block = np.zeros((16, 16), bool)
    block[4:9, 4:9] = True
    assert int(boundary(block).sum()) == 16
    assert int(boundary(np.zeros((4, 4), bool)).sum()) == 0
    res = connected_components_error(block, block, None, 0.5)
    assert res["cc_error"] == 0.0
    split = block.copy()
    split[4:9, 6] = False
    res2 = connected_components_error(split, block, None, 0.5)
    assert res2["cc_pred"] == 2 and res2["cc_gt"] == 1 and res2["cc_error"] == 1.0


def test_vessel_caliber_estimates_bar_widths():
    for width in (3, 5, 9):
        gt = np.zeros((48, 48), bool)
        top = 20 - width // 2
        gt[top:top + width, 4:44] = True
        cal = vessel_caliber(gt)
        assert np.median(cal[gt]) == pytest.approx(float(width))
        assert cal[~gt].max() == 0.0


def test_vessel_scale_layers_perfect_and_empty_prediction():
    gt = np.zeros((48, 48), bool)
    gt[6:9, 4:44] = True  # 3 px -> thin
    gt[28:37, 4:44] = True  # 9 px -> thick
    res = vessel_scale_metrics(gt, gt, None, 0.5)
    assert res["thin_n"] > 0 and res["thick_n"] > 0
    assert res["thin_recall"] == pytest.approx(1.0)
    assert res["thick_recall"] == pytest.approx(1.0)
    assert res["thin_dice"] > 0.9 and res["thick_dice"] > 0.9
    if res["mid_n"] == 0:
        assert math.isnan(res["mid_dice"])
    empty = vessel_scale_metrics(np.zeros_like(gt), gt, None, 0.5)
    assert empty["thin_recall"] == 0.0 and empty["thick_recall"] == 0.0
    assert empty["thin_dice"] == 0.0 and empty["thick_dice"] == 0.0


def test_evaluate_image_has_exact_metric_keys_and_summarize_skips_nan():
    gt = np.zeros((32, 32), np.uint8)
    gt[14:17, 4:28] = 1
    prob = np.where(gt > 0, 0.8, 0.05)
    row = evaluate_image(prob, gt, None, 0.5)
    assert list(row.keys()) == METRIC_KEYS
    assert all(isinstance(row[k], (int, float)) for k in METRIC_KEYS)
    summary = summarize([{"f1": 1.0, "hd95": float("nan")}, {"f1": 0.5, "hd95": 4.0}])
    assert summary["f1"]["mean"] == pytest.approx(0.75)
    assert summary["f1"]["sd"] == pytest.approx(np.std([1.0, 0.5], ddof=1))
    assert summary["hd95"]["n"] == 1 and summary["hd95"]["mean"] == pytest.approx(4.0)
