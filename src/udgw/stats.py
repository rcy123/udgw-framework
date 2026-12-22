"""Paired per-image statistics.

The unit of analysis is the image (or subject), never a seed: each experiment
is run once, so a comparison is a paired test over the images of a split.
Reported quantities per comparison: mean difference, two-sided Wilcoxon
signed-rank p, Holm-adjusted p across the family of comparisons of a metric,
a percentile bootstrap CI of the mean difference, and the matched-pairs
rank-biserial effect size.

Small-sample caveat: with n non-zero paired differences the smallest attainable
exact two-sided p is 2 / 2**n (e.g. n=4 -> 0.125), so a 4-image split can never
reach alpha=0.05.  That is a property of the data, not evidence of equivalence.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon


def paired_test(a, b) -> dict:
    """Two-sided paired Wilcoxon signed-rank test on ``a - b`` (a = candidate, b = reference)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same length")
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    n = int(a.size)
    diff = a - b
    out = {
        "n": n,
        "mean_a": float(a.mean()) if n else float("nan"),
        "mean_b": float(b.mean()) if n else float("nan"),
        "mean_diff": float(diff.mean()) if n else float("nan"),
        "n_improved": int((diff > 0).sum()),
        "n_worse": int((diff < 0).sum()),
        "n_tied": int((diff == 0).sum()),
        "statistic": float("nan"),
        "p_value": float("nan"),
        "effect_size": float("nan"),
    }
    nonzero = diff[diff != 0]
    if n == 0 or nonzero.size == 0:
        out["statistic"] = 0.0
        out["p_value"] = 1.0 if n > 0 else float("nan")
        out["effect_size"] = 0.0 if n > 0 else float("nan")
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto")
    ranks = rankdata(np.abs(nonzero))
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    out["statistic"] = float(res.statistic)
    out["p_value"] = float(res.pvalue)
    out["effect_size"] = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0
    return out


def holm_adjust(p_values) -> list[float]:
    """Holm step-down adjusted p-values (NaN entries stay NaN)."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    if finite.size == 0:
        return out.tolist()
    order = finite[np.argsort(p[finite])]
    m = int(finite.size)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * float(p[idx]))
        out[idx] = min(running, 1.0)
    return out.tolist()


def bootstrap_ci(diffs, *, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, d.size, size=(int(n_boot), d.size))
    means = d[samples].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def read_per_image(path: str | Path) -> dict[str, dict[str, float]]:
    """Read a per-image CSV produced by ``udgw eval`` -> {image_id: {metric: value}}."""
    rows: dict[str, dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            values = {}
            for key, value in record.items():
                if key in ("image_id", "role") or value in (None, ""):
                    continue
                values[key] = float(value)
            rows[record["image_id"]] = values
    return rows


def compare_methods(runs: dict[str, dict[str, dict[str, float]]], *, reference: str | None = None,
                    metrics: list[str] | None = None, n_boot: int = 5000, seed: int = 0) -> dict:
    """Compare every run against a reference on shared images, per metric.

    ``runs`` maps a method label to {image_id: {metric: value}}.  The Holm
    correction is applied across the comparisons of one metric (the family).
    """
    labels = list(runs)
    if len(labels) < 2:
        raise ValueError("compare_methods needs at least two runs")
    ref = reference or labels[0]
    if ref not in runs:
        raise ValueError(f"reference {ref!r} not among runs {labels}")
    if metrics is None:
        metrics = ["f1", "cl_dice", "auc_roc"]
    result: dict = {"reference": ref, "metrics": {}}
    for metric in metrics:
        ref_rows = runs[ref]
        comparisons: dict[str, dict] = {}
        pvals: list[float] = []
        labels_compared: list[str] = []
        for label in labels:
            if label == ref:
                continue
            other = runs[label]
            shared = sorted(set(ref_rows) & set(other))
            a = [other[i].get(metric, np.nan) for i in shared]
            b = [ref_rows[i].get(metric, np.nan) for i in shared]
            test = paired_test(a, b)
            diffs = np.asarray(a, float) - np.asarray(b, float)
            lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
            test.update({"ci_low": lo, "ci_high": hi, "n_shared_images": len(shared)})
            comparisons[label] = test
            pvals.append(test["p_value"])
            labels_compared.append(label)
        adjusted = holm_adjust(pvals)
        for label, p_adj in zip(labels_compared, adjusted):
            comparisons[label]["p_holm"] = float(p_adj)
        ref_vals = [r[metric] for r in ref_rows.values() if metric in r and np.isfinite(r[metric])]
        result["metrics"][metric] = {
            "reference_mean": float(np.mean(ref_vals)) if ref_vals else float("nan"),
            "comparisons": comparisons,
        }
    return result
