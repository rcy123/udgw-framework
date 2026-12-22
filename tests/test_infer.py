import numpy as np
import pytest
import torch

from udgw.infer import sliding_window_predict


class ConstLogits(torch.nn.Module):
    def __init__(self, value=0.0):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), self.value, dtype=x.dtype)


class FirstChannelEcho(torch.nn.Module):
    """Logit equals an affine transform of the first input channel (shape check)."""

    def forward(self, x):
        return x[:, :1]


def test_constant_model_gives_half_probability_and_correct_shape():
    image = np.random.default_rng(0).random((3, 40, 50)).astype(np.float32)
    model = ConstLogits(0.0)
    out = sliding_window_predict(model, image, patch_size=16, stride=8, device="cpu", batch_size=4)
    assert out.shape == (40, 50) and out.dtype == np.float32
    assert np.allclose(out, 0.5)


def test_non_divisible_sizes_are_padded_and_cropped():
    image = np.random.default_rng(1).random((3, 41, 53)).astype(np.float32)
    out = sliding_window_predict(ConstLogits(2.0), image, patch_size=16, stride=12, device="cpu", batch_size=5)
    assert out.shape == (41, 53)
    assert np.allclose(out, 1.0 / (1.0 + np.exp(-2.0)))


def test_identity_model_preserves_image_content():
    image = np.random.default_rng(2).random((3, 32, 32)).astype(np.float32)
    out = sliding_window_predict(FirstChannelEcho(), image, patch_size=16, stride=16, device="cpu")
    expected = 1.0 / (1.0 + np.exp(-image[0]))
    assert np.allclose(out, expected, atol=1e-5)


def test_rejects_non_image_input():
    with pytest.raises(ValueError):
        sliding_window_predict(ConstLogits(), np.zeros((32, 32), np.float32))
