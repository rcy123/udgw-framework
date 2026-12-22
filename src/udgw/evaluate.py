"""Evaluate a checkpoint and write per-image metrics + audit-trail entries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from .config import RunConfig
from .data import PreprocessState, discover, load_eval_sample
from .infer import sliding_window_predict
from .metrics import METRIC_KEYS, evaluate_image, summarize
from .models import build_model
from .protocol import (
    BlindReuseError, EvaluationLedger, RoleRegistry, Split, sha256_file, validate_split,
)
from .train import load_checkpoint


class EvaluationError(RuntimeError):
    """Raised when an evaluation request is invalid."""


def _checkpoint_path(run_dir: Path, checkpoint: str) -> Path:
    if checkpoint.endswith(".pt"):
        path = Path(checkpoint)
        if path.is_absolute() or path.exists():
            return path
        return run_dir / path
    return run_dir / f"{checkpoint}.pt"


def evaluate_run(run_dir: str | Path, *, checkpoint: str = "best", split: str = "test",
                 role: str | None = None, device: str | None = None, out_dir: str | Path | None = None,
                 protocol_dir: str | Path | None = None, force_blind: bool = False) -> dict:
    """Run sliding-window inference on the requested split and record the result."""
    run_dir = Path(run_dir)
    ckpt_path = _checkpoint_path(run_dir, checkpoint)
    if not ckpt_path.exists():
        raise EvaluationError(f"checkpoint not found: {ckpt_path}")
    ck = load_checkpoint(ckpt_path)
    cfg = RunConfig.from_dict(ck["config"])
    cfg.validate()
    split_obj = Split.from_dict(ck["split"])
    index = discover(cfg.resolve_data_root(), cfg.dataset)
    validate_split(split_obj, list(index.samples))
    ids = list(split_obj.test_ids) if split == "test" else list(split_obj.val_ids) if split == "val" else []
    if not ids:
        raise EvaluationError(f"split {split!r} is empty for {cfg.dataset}")

    proto_dir = Path(protocol_dir) if protocol_dir else cfg.resolve_protocol_dir()
    registry = RoleRegistry.load(proto_dir / "registry.json")
    if not (proto_dir / "registry.json").exists():
        proto_dir.mkdir(parents=True, exist_ok=True)
        registry.save(proto_dir / "registry.json")
    effective_role = registry.resolve_role(cfg.dataset, split, role)
    ledger = EvaluationLedger(proto_dir / "evaluation_ledger.jsonl")
    if effective_role == "blind":
        if split != "test":
            raise EvaluationError("blind evaluation must use the official test split")
        if ledger.has_blind(cfg.dataset) and not force_blind:
            raise BlindReuseError(
                f"{cfg.dataset} has already been used as a blind test set; a second use is refused"
            )

    ckpt_sha = sha256_file(ckpt_path)
    state = PreprocessState.from_dict(ck["preprocess_state"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg.model.name, cfg.model.params).to(dev)
    model.load_state_dict(ck["model_state"])
    model.eval()

    rows = []
    for sid in ids:
        sample = index.get(sid)
        image, mask, fov = load_eval_sample(sample, state)
        prob = sliding_window_predict(
            model, image, patch_size=cfg.infer.patch_size, stride=cfg.infer.stride,
            device=dev, batch_size=cfg.infer.batch_size, amp=cfg.infer.amp,
        )
        row = {"image_id": sid, "role": effective_role}
        row.update(evaluate_image(prob, mask, fov, cfg.select.threshold))
        rows.append(row)

    summary = summarize(rows)
    out = Path(out_dir) if out_dir else run_dir / f"eval_{split}"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"per_image_{split}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "role"] + METRIC_KEYS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    result = {
        "run": run_dir.name,
        "checkpoint": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "dataset": cfg.dataset,
        "split": split,
        "role": effective_role,
        "n_images": len(ids),
        "threshold": cfg.select.threshold,
        "config_hash": cfg.config_hash(),
        "split_hash": split_obj.hash(),
        "metrics": summary,
        "per_image_csv": str(csv_path),
    }
    summary_path = out / f"summary_{split}.json"
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    entry = {
        "kind": "evaluation", "dataset": cfg.dataset, "split": split, "role": effective_role,
        "run": run_dir.name, "checkpoint": ckpt_path.name, "checkpoint_sha256": ckpt_sha,
        "config_hash": cfg.config_hash(), "split_hash": split_obj.hash(), "n_images": len(ids),
        "per_image_csv": str(csv_path), "summary_json": str(summary_path),
    }
    if effective_role == "blind" and force_blind and ledger.has_blind(cfg.dataset):
        entry["overrode_blind_once"] = True
    ledger.append(entry)
    return result
