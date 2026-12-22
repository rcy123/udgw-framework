import numpy as np
import pytest
import torch
from PIL import Image

from udgw.data import (
    DataError, DatasetIndex, PatchDataset, PatchSampler, PreprocessState,
    apply_preprocessor, discover, fit_preprocessor, load_eval_sample, preload_arrays,
)
from udgw.protocol import Sample


def _write_pair(folder, name, rgb, mask, fov):
    folder.mkdir(parents=True, exist_ok=True)
    img_path = folder / f"{name}.png"
    mask_path = folder / f"{name}_mask.png"
    fov_path = folder / f"{name}_fov.png"
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(img_path)
    Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").save(mask_path)
    Image.fromarray((fov > 0).astype(np.uint8) * 255, mode="L").save(fov_path)
    return Sample(id=name, subject=name, image=str(img_path), mask=str(mask_path), fov=str(fov_path))


def test_discover_drive_layout_including_official_test(mini_drive):
    index = discover(mini_drive.parent, "DRIVE")
    ids = index.ids()
    assert len(ids) == 8
    assert index.official_test_ids == ("01", "02")
    assert "21" in ids and "26" in ids
    sample = index.get("21")
    assert sample.mask.endswith("21_manual1.gif")
    assert sample.fov.endswith("21_training_mask.gif")
    with pytest.raises(DataError, match="unknown sample id"):
        index.get("does-not-exist")


def test_discover_hrf_dedupes_mixed_image_extensions(tmp_path):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    base = tmp_path / "HRF"
    for subset, filename, manual in (("healthy", "01_h.jpg", "01_h.tif"), ("healthy", "02_h.jpg", "02_h.tif"),
                                     ("diabetic_retinopathy", "01_dr.JPG", "01_dr.tif")):
        (base / subset).mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (12, 12, 3), dtype=np.uint8), mode="RGB").save(base / subset / filename)
        (base / f"{subset}_manualsegm").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((12, 12), np.uint8), mode="L").save(base / f"{subset}_manualsegm" / manual)
    index = discover(tmp_path, "HRF")
    ids = index.ids()
    assert len(ids) == len(set(ids)) == 3
    assert set(index.official_test_ids) == set(ids)
    assert index.get("healthy/01_h").fov is None


def test_discover_reports_missing_data(tmp_path):
    with pytest.raises(DataError, match="no images"):
        discover(tmp_path, "DRIVE")
    with pytest.raises(DataError, match="unknown dataset"):
        discover(tmp_path, "LISA")


def test_fit_preprocessor_uses_only_fov_pixels(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.integers(40, 90, size=(20, 20, 3), dtype=np.uint8)
    altered = base.copy()
    altered[:2, :, :] = 255  # outside the FOV
    altered[:, :2, :] = 255
    fov = np.zeros((20, 20), bool)
    fov[2:, 2:] = True
    mask = np.zeros((20, 20), np.uint8)
    mask[5:7, 5:15] = 1
    folder = tmp_path / "imgs"
    a = _write_pair(folder, "a", base, mask, fov)
    b = _write_pair(folder, "b", altered, mask, fov)
    idx_a = DatasetIndex("DRIVE", (a,), ())
    idx_b = DatasetIndex("DRIVE", (b,), ())
    sa = fit_preprocessor(idx_a, ["a"])
    sb = fit_preprocessor(idx_b, ["b"])
    assert np.allclose(sa.mean, sb.mean)
    assert np.allclose(sa.std, sb.std)
    assert np.allclose(sa.z_low, sb.z_low) and np.allclose(sa.z_high, sb.z_high)
    assert sa.fit_ids == ["a"]
    # statistics reflect only the FOV region
    expected_mean = base[2:, 2:, :].reshape(-1, 3).mean(axis=0)
    assert np.allclose(sa.mean, expected_mean, atol=1e-4)


def test_preprocessor_output_contract(tmp_path):
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), np.uint8)
    mask[10:13, 4:28] = 1
    fov = np.ones((32, 32), bool)
    sample = _write_pair(tmp_path / "x", "a", rgb, mask, fov)
    index = DatasetIndex("DRIVE", (sample,), ())
    state = fit_preprocessor(index, ["a"])
    out1 = apply_preprocessor(rgb, state)
    out2 = apply_preprocessor(rgb, state)
    assert out1.shape == (3, 32, 32) and out1.dtype == np.float32
    assert out1.min() >= 0.0 and out1.max() <= 1.0
    assert np.array_equal(out1, out2)
    state_rt = PreprocessState.from_dict(state.to_dict())
    assert np.array_equal(apply_preprocessor(rgb, state_rt), out1)
    green = fit_preprocessor(index, ["a"], mode="green")
    assert apply_preprocessor(rgb, green).shape == (1, 32, 32)
    image, m, f = load_eval_sample(sample, state)
    assert image.shape == (3, 32, 32) and m.shape == (32, 32) and f.dtype == bool


def test_patch_sampler_bounds_reproducibility_and_foreground():
    fovs, masks = [], []
    for _ in range(3):
        m = np.zeros((48, 64), np.uint8)
        m[20:23, 10:50] = 1
        f = np.zeros((48, 64), bool)
        f[2:46, 2:62] = True
        fovs.append(f)
        masks.append(m)
    sampler = PatchSampler(fovs, masks, patch_size=16, foreground_fraction=0.5, seed=3)
    c1 = sampler.sample(30, epoch=0)
    c2 = sampler.sample(30, epoch=0)
    assert c1 == c2
    assert len(c1) == 30
    for c in c1:
        assert 0 <= c.image_index < 3
        assert 0 <= c.y <= 48 - 16 and 0 <= c.x <= 64 - 16
        if c.centered_on_foreground:
            patch = masks[c.image_index][c.y:c.y + 16, c.x:c.x + 16]
            assert patch.any()
    assert any(c.centered_on_foreground for c in c1)
    c3 = sampler.sample(30, epoch=1)
    assert c1 != c3
    with pytest.raises(DataError):
        PatchSampler([np.ones((8, 8), bool)], [np.zeros((8, 8), np.uint8)], patch_size=16)


def test_preload_and_patch_dataset_contract(mini_drive):
    index = discover(mini_drive.parent, "DRIVE")
    train_ids = index.ids()[:6]
    state = fit_preprocessor(index, train_ids)
    images, masks = preload_arrays(index, train_ids, state)
    assert images.shape[0] == 6 and images.shape[1] == 3
    assert images.dtype == np.float32 and masks.dtype == np.uint8
    assert images.min() >= 0.0 and images.max() <= 1.0
    coords = PatchSampler([np.ones((48, 48), bool)] * 6, list(masks), 16, 0.5, seed=0).sample(8, 0)
    ds_a = PatchDataset(images, masks, coords, 16, augment=True, seed=0, epoch=0)
    ds_b = PatchDataset(images, masks, coords, 16, augment=True, seed=0, epoch=0)
    x, y = ds_a[2]
    assert x.shape == (3, 16, 16) and y.shape == (1, 16, 16)
    assert x.dtype == torch.float32 and y.dtype == torch.float32
    xb, yb = ds_b[2]
    assert torch.equal(x, xb) and torch.equal(y, yb)


def test_preload_rejects_mixed_sizes(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path / "imgs"
    a = _write_pair(folder, "a", rng.integers(0, 200, (20, 20, 3), dtype=np.uint8),
                    np.zeros((20, 20), np.uint8), np.ones((20, 20), bool))
    b = _write_pair(folder, "b", rng.integers(0, 200, (24, 24, 3), dtype=np.uint8),
                    np.zeros((24, 24), np.uint8), np.ones((24, 24), bool))
    index = DatasetIndex("DRIVE", (a, b), ())
    state = fit_preprocessor(index, ["a"])
    with pytest.raises(DataError, match="mixed sizes"):
        preload_arrays(index, ["a", "b"], state)
