import csv

import numpy as np
import pytest

from udgw.stats import bootstrap_ci, compare_methods, holm_adjust, paired_test, read_per_image


def test_paired_test_all_improved_matches_exact_wilcoxon():
    b = np.array([0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77])
    a = b + 0.01
    res = paired_test(a, b)
    assert res["n"] == 8
    assert res["n_improved"] == 8 and res["n_worse"] == 0 and res["n_tied"] == 0
    assert res["p_value"] == pytest.approx(2 / 2 ** 8)
    assert res["effect_size"] == pytest.approx(1.0)
    assert res["mean_diff"] == pytest.approx(0.01)


def test_small_sample_floor_is_theoretical_minimum():
    b = np.array([0.70, 0.71, 0.72, 0.73])
    res = paired_test(b + 0.01, b)
    assert res["p_value"] == pytest.approx(0.125)
    assert res["p_value"] > 0.05


def test_paired_test_ties_and_nan_handling():
    same = np.array([0.5, 0.6, 0.7])
    res = paired_test(same, same)
    assert res["p_value"] == 1.0 and res["effect_size"] == 0.0
    a = np.array([0.5, np.nan, 0.8, 0.9])
    b = np.array([0.4, 0.5, 0.7, 0.95])
    res2 = paired_test(a, b)
    assert res2["n"] == 3
    with pytest.raises(ValueError):
        paired_test(np.array([1.0, 2.0]), np.array([1.0]))


def test_holm_adjust_hand_computed():
    p = [0.01, 0.04, 0.03]
    adj = holm_adjust(p)
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    mixed = holm_adjust([0.5, float("nan"), 0.01])
    assert mixed[0] == pytest.approx(0.5)
    assert np.isnan(mixed[1])
    assert mixed[2] == pytest.approx(0.02)
    assert holm_adjust([1.0, 1.0]) == pytest.approx([1.0, 1.0])


def test_bootstrap_ci_constant_and_ordering():
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0, 1.0], n_boot=200, seed=0)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    diffs = np.array([0.001, 0.002, -0.001, 0.004, 0.003, 0.002])
    lo, hi = bootstrap_ci(diffs, n_boot=2000, seed=0)
    assert lo <= diffs.mean() <= hi
    assert lo < hi


def _write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_read_per_image_and_compare_methods(tmp_path):
    cols = ["image_id", "role", "f1", "cl_dice"]
    rows_a = [{"image_id": f"img{i}", "role": "exploratory", "f1": 0.80 + i * 0.01, "cl_dice": 0.80}
              for i in range(6)]
    rows_b = [{"image_id": f"img{i}", "role": "exploratory", "f1": 0.79 + i * 0.01, "cl_dice": 0.78}
              for i in range(6)]
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    _write_csv(pa, rows_a, cols)
    _write_csv(pb, rows_b, cols)
    ra, rb = read_per_image(pa), read_per_image(pb)
    assert ra["img0"]["f1"] == pytest.approx(0.80)
    out = compare_methods({"candidate": ra, "baseline": rb}, reference="baseline",
                          metrics=["f1", "cl_dice"], n_boot=500, seed=0)
    f1 = out["metrics"]["f1"]
    assert set(f1["comparisons"]) == {"candidate"}
    comp = f1["comparisons"]["candidate"]
    assert comp["n_shared_images"] == 6
    assert comp["mean_diff"] == pytest.approx(0.01)
    assert comp["n_improved"] == 6
    assert comp["p_value"] == pytest.approx(2 / 2 ** 6)
    assert comp["p_holm"] == pytest.approx(comp["p_value"])
    assert comp["ci_low"] <= comp["mean_diff"] <= comp["ci_high"]
    assert "p_holm" in out["metrics"]["cl_dice"]["comparisons"]["candidate"]


def test_compare_methods_uses_shared_images_only(tmp_path):
    cols = ["image_id", "role", "f1"]
    pa = tmp_path / "a.csv"
    pb = tmp_path / "b.csv"
    _write_csv(pa, [{"image_id": "x", "role": "dev", "f1": 0.9},
                    {"image_id": "y", "role": "dev", "f1": 0.8}], cols)
    _write_csv(pb, [{"image_id": "x", "role": "dev", "f1": 0.85}], cols)
    out = compare_methods({"a": read_per_image(pa), "b": read_per_image(pb)},
                          reference="b", metrics=["f1"], n_boot=100)
    comp = out["metrics"]["f1"]["comparisons"]["a"]
    assert comp["n_shared_images"] == 1
    assert comp["mean_diff"] == pytest.approx(0.05)
