"""U-Net baseline (Ronneberger et al.) with explicit configuration knobs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, mid_ch: int | None = None,
                 norm: str = "bn", dropout: float = 0.0):
        super().__init__()
        mid = mid_ch or out_ch
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            _norm_layer(norm, mid),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=False),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _norm_layer(norm: str, channels: int) -> nn.Module:
    if norm == "bn":
        return nn.BatchNorm2d(channels)
    if norm == "gn":
        groups = 8
        while groups > 1 and channels % groups:
            groups //= 2
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"unsupported norm {norm!r}")


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, norm: str = "bn", dropout: float = 0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch, norm=norm, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, bilinear: bool, norm: str = "bn", dropout: float = 0.0):
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2, norm=norm, dropout=dropout)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch, norm=norm, dropout=dropout)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        dy = x2.shape[2] - x1.shape[2]
        dx = x2.shape[3] - x1.shape[3]
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class UNet(nn.Module):
    """5-level U-Net; output is raw logits [N, out_channels, H, W]."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, *, base_channels: int = 64,
                 dropout: float = 0.0, norm: str = "bn", up_mode: str = "deconv"):
        super().__init__()
        if up_mode not in ("deconv", "bilinear"):
            raise ValueError(f"unsupported up_mode {up_mode!r}")
        if base_channels < 1:
            raise ValueError("base_channels must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        c = int(base_channels)
        bilinear = up_mode == "bilinear"
        factor = 2 if bilinear else 1
        kw = {"norm": norm, "dropout": dropout}
        self.inc = DoubleConv(in_channels, c, **kw)
        self.down1 = Down(c, 2 * c, **kw)
        self.down2 = Down(2 * c, 4 * c, **kw)
        self.down3 = Down(4 * c, 8 * c, **kw)
        self.down4 = Down(8 * c, 16 * c // factor, **kw)
        self.up1 = Up(16 * c, 8 * c // factor, bilinear=bilinear, **kw)
        self.up2 = Up(8 * c, 4 * c // factor, bilinear=bilinear, **kw)
        self.up3 = Up(4 * c, 2 * c // factor, bilinear=bilinear, **kw)
        self.up4 = Up(2 * c, c, bilinear=bilinear, **kw)
        self.outc = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


_ALLOWED_KEYS = ("in_channels", "out_channels", "base_channels", "dropout", "norm", "up_mode")


@register("unet")
def _build_unet(params: dict) -> nn.Module:
    unknown = sorted(set(params) - set(_ALLOWED_KEYS))
    if unknown:
        raise ValueError(f"unet: unknown params {unknown}; allowed {list(_ALLOWED_KEYS)}")
    return UNet(**params)
