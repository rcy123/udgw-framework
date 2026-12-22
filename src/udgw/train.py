"""Single-path training loop.

``fit()`` is the only training path: method differences live in model params
and config fields, never in ``if`` branches inside the loop.  Everything that
determines a run (config, split, preprocessing state) is stored in checkpoints
and in the run directory, and a run with the same seed is reproducible.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import RunConfig, ConfigError
from .data import (
    PatchDataset, PatchSampler, PreprocessState, discover, fit_preprocessor,
    load_eval_sample, load_fov, preload_arrays,
)
from .infer import sliding_window_predict
from .losses import build_criterion
from .metrics import evaluate_image, summarize
from .models import build_model
from .protocol import Split, make_split, validate_split


# ------------------------------------------------------------------- utilities
def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:  # older torch
            torch.use_deterministic_algorithms(True)


def build_optimizer(model: nn.Module, cfg: RunConfig) -> torch.optim.Optimizer:
    params = model.parameters()
    if cfg.optim.name == "adam":
        return torch.optim.Adam(params, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    if cfg.optim.name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    if cfg.optim.name == "sgd":
        return torch.optim.SGD(params, lr=cfg.optim.lr, momentum=0.9, weight_decay=cfg.optim.weight_decay)
    raise ConfigError(f"unknown optimizer {cfg.optim.name!r}")


def build_scheduler(optimizer, cfg: RunConfig, updates_per_epoch: int):
    """Return (scheduler, steps_per_update). ``None`` when constant LR."""
    sched = cfg.schedule
    if sched.name == "constant":
        return None, False
    per_update = sched.unit == "update"
    total = updates_per_epoch * cfg.train.epochs if per_update else cfg.train.epochs
    warmup = min(sched.warmup_updates, max(total - 1, 0)) if per_update else 0
    base_lr = cfg.optim.lr
    eta_min = sched.eta_min

    def factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(total - warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (eta_min + (base_lr - eta_min) * cosine) / base_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), per_update


class ModelEMA:
    """Exponential moving average of model weights (updated per optimizer step)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for ema_p, p in zip(self.module.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for ema_b, b in zip(self.module.buffers(), model.buffers()):
            ema_b.copy_(b)


# ---------------------------------------------------------------- train epoch
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, *, grad_accum, grad_clip,
                    scheduler=None, scheduler_per_update: bool = False, ema: ModelEMA | None = None) -> dict:
    model.train()
    total_loss = 0.0
    seen = 0
    micro = 0
    updates = 0
    optimizer.zero_grad(set_to_none=True)
    use_amp = scaler is not None and scaler.is_enabled()
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        scaled = loss / grad_accum
        if use_amp:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        total_loss += float(loss.detach()) * int(images.shape[0])
        seen += int(images.shape[0])
        micro += 1
        if micro % grad_accum == 0:
            did_step = True
            if use_amp:
                scale_before = scaler.get_scale()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                did_step = scaler.get_scale() >= scale_before
            else:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if did_step:
                updates += 1
                if ema is not None:
                    ema.update(model)
                if scheduler is not None and scheduler_per_update:
                    scheduler.step()
    return {"train_loss": total_loss / max(seen, 1), "updates": updates, "samples": seen}


# ------------------------------------------------------------------ validation
def validate_full(model, index, ids: list[str], state: PreprocessState, infer_cfg,
                  threshold: float, device) -> dict:
    """Full-image sliding-window validation; macro metrics over images."""
    was_training = model.training
    model.eval()
    rows = []
    try:
        for sid in ids:
            sample = index.get(sid)
            image, mask, fov = load_eval_sample(sample, state)
            prob = sliding_window_predict(
                model, image, patch_size=infer_cfg.patch_size, stride=infer_cfg.stride,
                device=device, batch_size=infer_cfg.batch_size, amp=infer_cfg.amp,
            )
            row = evaluate_image(prob, mask, fov, threshold)
            row["image_id"] = sid
            rows.append(row)
    finally:
        model.train(was_training)
    summary = summarize(rows)
    return {
        "macro_auc": summary["auc_roc"]["mean"],
        "macro_f1": summary["f1"]["mean"],
        "macro_cl_dice": summary["cl_dice"]["mean"],
        "per_image": rows,
    }


# ---------------------------------------------------------------- checkpoints
def load_checkpoint(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _cpu_state(module: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _snapshot(cfg: RunConfig, split: Split, state: PreprocessState, *, model, ema, optimizer,
              scheduler, scaler, epoch: int, best: dict) -> dict:
    eval_module = ema.module if ema is not None else model
    return {
        "model_state": _cpu_state(eval_module),
        "raw_model_state": _cpu_state(model),
        "ema_state": _cpu_state(ema.module) if ema is not None else None,
        "ema_updates": int(ema.updates) if ema is not None else 0,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best": dict(best),
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash(),
        "dataset": cfg.dataset,
        "split": {**split.to_dict(), "hash": split.hash()},
        "preprocess_state": state.to_dict(),
        "selection": {"metric": cfg.select.metric, "threshold": cfg.select.threshold},
    }


def _atomic_save(path: Path, payload: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------------- fit
def fit(cfg: RunConfig, *, run_dir: str | Path | None = None, resume: bool = False,
        device: str | None = None, max_epochs: int | None = None) -> dict:
    """Train one configuration end to end.  Returns a summary dictionary.

    ``max_epochs`` caps the loop for smoke runs and tests; resuming the same
    run later continues from the next epoch with bitwise-identical behaviour.
    """
    cfg.validate()
    run_dir = Path(run_dir) if run_dir is not None else cfg.resolve_run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(cfg.seed, cfg.train.deterministic)

    index = discover(cfg.resolve_data_root(), cfg.dataset)
    split = make_split(
        cfg.dataset, list(index.samples), list(index.official_test_ids),
        strategy=cfg.split.strategy, val_fraction=cfg.split.val_fraction, split_seed=cfg.split.split_seed,
    )
    validate_split(split, list(index.samples))
    if not split.train_ids:
        raise ConfigError(f"{cfg.dataset} has no development images to train on (blind-only dataset)")
    if not split.val_ids:
        raise ConfigError("validation split is empty: model selection impossible")

    # The run directory is append-only: an existing split must match exactly.
    split_path = run_dir / "split.json"
    split_doc = {**split.to_dict(), "hash": split.hash()}
    if split_path.exists():
        existing = json.loads(split_path.read_text(encoding="utf-8"))
        if existing.get("hash") != split.hash():
            raise ConfigError("run_dir already holds a different split; refusing to mix experiments")
    else:
        split_path.write_text(json.dumps(split_doc, indent=2) + "\n", encoding="utf-8")

    # Preprocess only the first time; a resumed run reuses the stored state.
    state_path = run_dir / "preprocess.json"
    if state_path.exists():
        state = PreprocessState.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
        if state.fit_ids != list(split.train_ids):
            raise ConfigError("preprocess.json was fitted on a different training split")
    else:
        state = fit_preprocessor(index, split.train_ids)
        state_path.write_text(json.dumps(state.to_dict(), indent=2) + "\n", encoding="utf-8")

    images, masks = preload_arrays(index, split.train_ids, state)
    fovs, train_masks = [], []
    for i, sid in enumerate(split.train_ids):
        fov = load_fov(index.get(sid).fov)
        fovs.append(np.ones(masks.shape[1:], dtype=bool) if fov is None else fov)
        train_masks.append(masks[i] > 0)
    sampler = PatchSampler(fovs, train_masks, cfg.patch.size,
                           foreground_fraction=cfg.patch.foreground_fraction, seed=cfg.seed)

    model = build_model(cfg.model.name, cfg.model.params).to(dev)
    if cfg.train.init_from:
        init = load_checkpoint(cfg.train.init_from)
        sd = init.get("model_state", init)
        model.load_state_dict(sd)
    criterion = build_criterion(cfg.loss)
    optimizer = build_optimizer(model, cfg)
    updates_per_epoch = cfg.train.patches_per_epoch // (cfg.train.batch_size * cfg.train.grad_accum)
    scheduler, scheduler_per_update = build_scheduler(optimizer, cfg, updates_per_epoch)
    ema = ModelEMA(model, cfg.train.ema_decay) if cfg.train.ema_decay > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (cfg.train.amp and dev.type == "cuda") else None

    history_path = run_dir / "history.jsonl"
    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"
    start_epoch = 0
    best = {"epoch": -1, "value": float("-inf"), "metric": cfg.select.metric}

    if resume:
        if not latest_path.exists():
            raise ConfigError(f"resume requested but {latest_path} does not exist")
        ck = load_checkpoint(latest_path)
        if ck.get("config_hash") != cfg.config_hash():
            raise ConfigError("resume config differs from the checkpoint's config")
        model.load_state_dict(ck["raw_model_state"])
        if ema is not None:
            ema.module.load_state_dict(ck["ema_state"])
            ema.updates = int(ck.get("ema_updates", 0))
        optimizer.load_state_dict(ck["optimizer_state"])
        if scheduler is not None and ck.get("scheduler_state") is not None:
            scheduler.load_state_dict(ck["scheduler_state"])
        if scaler is not None and ck.get("scaler_state") is not None:
            scaler.load_state_dict(ck["scaler_state"])
        start_epoch = int(ck["epoch"])  # 1-based: the next epoch index
        best = dict(ck["best"])

    select_key = cfg.select.metric
    last_epoch_index = min(cfg.train.epochs, int(max_epochs)) if max_epochs is not None else cfg.train.epochs
    stale = 0
    last_record: dict = {}
    for epoch_index in range(start_epoch, last_epoch_index):
        epoch = epoch_index + 1
        t0 = time.time()
        coords = sampler.sample(cfg.train.patches_per_epoch, epoch_index)
        dataset = PatchDataset(images, masks, coords, cfg.patch.size,
                               augment=cfg.patch.augment, seed=cfg.seed, epoch=epoch_index)
        loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=cfg.train.num_workers, drop_last=False)
        log = train_one_epoch(
            model, loader, criterion, optimizer, scaler, dev,
            grad_accum=cfg.train.grad_accum, grad_clip=cfg.optim.grad_clip,
            scheduler=scheduler, scheduler_per_update=scheduler_per_update, ema=ema,
        )
        if scheduler is not None and not scheduler_per_update:
            scheduler.step()
        eval_model = ema.module if ema is not None else model
        val = validate_full(eval_model, index, split.val_ids, state, cfg.infer, cfg.select.threshold, dev)
        value = float(val[select_key])
        if not math.isfinite(value):
            value = float("-inf")
        improved = best["epoch"] < 0 or value > best["value"] + 1e-12
        if improved:
            best = {"epoch": epoch, "value": value, "metric": cfg.select.metric}
            stale = 0
        else:
            stale += 1

        record = {
            "epoch": epoch, "train_loss": log["train_loss"], "updates": log["updates"],
            "seconds": round(time.time() - t0, 2),
            "macro_auc": val["macro_auc"], "macro_f1": val["macro_f1"], "macro_cl_dice": val["macro_cl_dice"],
            "best_epoch": best["epoch"], "best_value": best["value"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        last_record = record
        with open(history_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        snap_kwargs = dict(model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                           scaler=scaler, epoch=epoch, best=best)
        _atomic_save(latest_path, _snapshot(cfg, split, state, **snap_kwargs))
        if improved:
            _atomic_save(best_path, _snapshot(cfg, split, state, **snap_kwargs))
        if epoch % cfg.train.save_every == 0 or epoch == cfg.train.epochs:
            _atomic_save(run_dir / f"model_epoch_{epoch}.pt", _snapshot(cfg, split, state, **snap_kwargs))

        patience = cfg.train.early_stop_patience
        if patience > 0 and stale >= patience:
            break

    result = {
        "run_dir": str(run_dir),
        "best": best,
        "last_epoch": last_record.get("epoch"),
        "history": [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()],
    }
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
