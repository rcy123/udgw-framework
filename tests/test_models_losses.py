import pytest
import torch

from udgw.config import LossConfig
from udgw.losses import BCEDiceLoss, DiceLoss, build_criterion
from udgw.models import UnknownModelError, available_models, build_model


def test_registry_and_unet_forward_shape():
    assert "unet" in available_models()
    model = build_model("unet", {"base_channels": 4})
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    assert y.shape == (2, 1, 32, 32)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_registry_rejects_unknown_model_and_params():
    with pytest.raises(UnknownModelError):
        build_model("no_such_model")
    with pytest.raises(ValueError, match="unknown params"):
        build_model("unet", {"base_channels": 4, "bogus": 1})


def test_dice_loss_perfect_prediction_is_near_zero():
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    logits = torch.where(target > 0.5, 10.0, -10.0)
    loss = DiceLoss()(logits, target)
    assert float(loss) < 1e-3


def test_bce_dice_is_differentiable_and_finite():
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss = BCEDiceLoss(1.0)(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_build_criterion_names():
    assert isinstance(build_criterion(LossConfig(name="bce")), torch.nn.BCEWithLogitsLoss)
    assert isinstance(build_criterion(LossConfig(name="dice")), DiceLoss)
    assert isinstance(build_criterion(LossConfig(name="bce_dice", dice_weight=0.5)), BCEDiceLoss)
