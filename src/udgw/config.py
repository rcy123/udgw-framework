"""Typed, strict experiment configuration.

One experiment is described by exactly one JSON file.  Unknown keys are
rejected instead of silently ignored, so an experiment's semantics can never
hide in an argparse default or in an unreviewed extra argument.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import typing
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    """Raised when a configuration is malformed or internally inconsistent."""


@dataclass
class SplitConfig:
    strategy: str = "subject"  # "image" | "subject"
    val_fraction: float = 0.2
    split_seed: int = 3407


@dataclass
class ModelConfig:
    name: str = "unet"
    params: dict = field(default_factory=dict)


@dataclass
class LossConfig:
    name: str = "bce"  # "bce" | "dice" | "bce_dice"
    dice_weight: float = 1.0


@dataclass
class OptimConfig:
    name: str = "adam"  # "adam" | "adamw" | "sgd"
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip: float = 0.0


@dataclass
class ScheduleConfig:
    name: str = "cosine"  # "cosine" | "constant"
    unit: str = "update"  # "update" | "epoch"
    eta_min: float = 1e-6
    warmup_updates: int = 0


@dataclass
class TrainConfig:
    epochs: int = 40
    patches_per_epoch: int = 16000
    batch_size: int = 32
    grad_accum: int = 2
    amp: bool = False
    num_workers: int = 0
    early_stop_patience: int = 10  # 0 disables early stopping
    ema_decay: float = 0.0  # 0 disables EMA
    deterministic: bool = True
    save_every: int = 10
    init_from: str | None = None


@dataclass
class PatchConfig:
    size: int = 128
    foreground_fraction: float = 0.0
    augment: bool = True


@dataclass
class InferConfig:
    patch_size: int = 128
    stride: int = 64
    batch_size: int = 16
    amp: bool = False


@dataclass
class SelectConfig:
    metric: str = "macro_auc"  # "macro_auc" | "macro_f1" | "macro_cl_dice"
    threshold: float = 0.5


@dataclass
class RunConfig:
    name: str = "run"
    seed: int = 1
    dataset: str = "DRIVE"
    data_root: str | None = None  # defaults to $UDGW_DATA_ROOT
    output_dir: str = "runs"
    protocol_dir: str | None = None  # defaults to $UDGW_PROTOCOL_DIR or <output_dir>/protocol
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    patch: PatchConfig = field(default_factory=PatchConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    select: SelectConfig = field(default_factory=SelectConfig)

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_dict(cls, data: dict) -> "RunConfig":
        return _build(cls, data, "config")

    @classmethod
    def load(cls, path: str | os.PathLike) -> "RunConfig":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"Config file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Config file is not valid JSON ({path}): {exc}") from exc
        cfg = cls.from_dict(data)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------- validation
    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("name must be a non-empty string")
        if self.seed < 0:
            raise ConfigError("seed must be non-negative")
        if self.dataset not in DATASETS:
            raise ConfigError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        s = self.split
        if s.strategy not in ("image", "subject"):
            raise ConfigError("split.strategy must be 'image' or 'subject'")
        if not 0.0 < s.val_fraction < 1.0:
            raise ConfigError("split.val_fraction must be in (0, 1)")
        t = self.train
        if t.epochs < 1 or t.patches_per_epoch < 1 or t.batch_size < 1 or t.grad_accum < 1:
            raise ConfigError("train.epochs/patches_per_epoch/batch_size/grad_accum must be positive")
        if t.patches_per_epoch % (t.batch_size * t.grad_accum) != 0:
            raise ConfigError(
                "train.patches_per_epoch must be divisible by batch_size * grad_accum "
                f"({t.patches_per_epoch} % {t.batch_size * t.grad_accum} != 0)"
            )
        if t.amp and self.infer.amp is not None and not isinstance(t.amp, bool):
            raise ConfigError("train.amp must be a boolean")
        if not 0.0 <= t.ema_decay < 1.0:
            raise ConfigError("train.ema_decay must be in [0, 1)")
        if t.early_stop_patience < 0:
            raise ConfigError("train.early_stop_patience must be >= 0")
        if t.save_every < 1:
            raise ConfigError("train.save_every must be >= 1")
        if t.num_workers < 0:
            raise ConfigError("train.num_workers must be >= 0")
        if not 0.0 <= self.patch.foreground_fraction <= 1.0:
            raise ConfigError("patch.foreground_fraction must be in [0, 1]")
        if self.patch.size < 8:
            raise ConfigError("patch.size must be >= 8")
        inf = self.infer
        if inf.patch_size < 8 or inf.stride < 1 or inf.batch_size < 1:
            raise ConfigError("infer.patch_size/stride/batch_size must be positive")
        if self.loss.name not in ("bce", "dice", "bce_dice"):
            raise ConfigError("loss.name must be one of bce, dice, bce_dice")
        if self.loss.dice_weight <= 0:
            raise ConfigError("loss.dice_weight must be positive")
        if self.optim.name not in ("adam", "adamw", "sgd"):
            raise ConfigError("optim.name must be one of adam, adamw, sgd")
        if self.optim.lr <= 0 or self.optim.weight_decay < 0 or self.optim.grad_clip < 0:
            raise ConfigError("optim.lr must be positive; weight_decay and grad_clip non-negative")
        sc = self.schedule
        if sc.name not in ("cosine", "constant") or sc.unit not in ("update", "epoch"):
            raise ConfigError("schedule.name must be cosine|constant and unit update|epoch")
        if sc.eta_min < 0 or sc.warmup_updates < 0:
            raise ConfigError("schedule.eta_min and warmup_updates must be non-negative")
        if not 0.0 < self.select.threshold < 1.0:
            raise ConfigError("select.threshold must be in (0, 1)")
        if self.select.metric not in ("macro_auc", "macro_f1", "macro_cl_dice"):
            raise ConfigError("select.metric must be macro_auc, macro_f1 or macro_cl_dice")
        if not isinstance(self.model.params, dict):
            raise ConfigError("model.params must be an object")

    # ------------------------------------------------------------- resolved paths
    def resolve_data_root(self) -> Path:
        root = self.data_root or os.environ.get("UDGW_DATA_ROOT")
        if not root:
            raise ConfigError("data_root is unset: set it in the config or export UDGW_DATA_ROOT")
        return Path(root)

    def resolve_protocol_dir(self) -> Path:
        root = self.protocol_dir or os.environ.get("UDGW_PROTOCOL_DIR")
        if root:
            return Path(root)
        return Path(self.output_dir) / "protocol"

    def resolve_run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


DATASETS = ("DRIVE", "STARE", "CHASEDB1", "HRF")


def _build(cls, data, path: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected an object, got {type(data).__name__}")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{path}: unknown field(s) {unknown}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        t = hints.get(f.name)
        if dataclasses.is_dataclass(t):
            kwargs[f.name] = _build(t, value, f"{path}.{f.name}")
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | os.PathLike) -> RunConfig:
    return RunConfig.load(path)
