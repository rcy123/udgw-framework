"""Command-line entry point: ``python -m udgw <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_train(args) -> int:
    from .config import load_config
    from .train import fit

    cfg = load_config(args.config)
    result = fit(cfg, run_dir=args.run_dir, resume=args.resume, device=args.device,
                 max_epochs=args.max_epochs)
    print(json.dumps({k: result[k] for k in ("run_dir", "best", "last_epoch")}, indent=2))
    return 0


def _cmd_eval(args) -> int:
    from .evaluate import evaluate_run

    res = evaluate_run(
        args.run, checkpoint=args.checkpoint, split=args.split, role=args.role,
        device=args.device, out_dir=args.out, protocol_dir=args.protocol_dir,
        force_blind=args.force_blind,
    )
    keys = ("f1", "cl_dice", "auc_roc", "hd95")
    headline = {k: res["metrics"][k]["mean"] for k in keys if k in res["metrics"]}
    print(json.dumps({"role": res["role"], "n_images": res["n_images"], "metrics": headline}, indent=2))
    return 0


def _cmd_stats(args) -> int:
    from .stats import compare_methods, read_per_image

    runs = {}
    for spec in args.csv:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = Path(spec).stem, spec
        runs[label] = read_per_image(path)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    result = compare_methods(runs, reference=args.reference, metrics=metrics,
                             n_boot=args.n_boot, seed=args.seed)
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _cmd_split(args) -> int:
    from .config import load_config
    from .data import discover
    from .protocol import make_split, validate_split

    cfg = load_config(args.config)
    index = discover(cfg.resolve_data_root(), cfg.dataset)
    split = make_split(cfg.dataset, list(index.samples), list(index.official_test_ids),
                       strategy=cfg.split.strategy, val_fraction=cfg.split.val_fraction,
                       split_seed=cfg.split.split_seed)
    validate_split(split, list(index.samples))
    print(json.dumps({**split.to_dict(), "hash": split.hash()}, indent=2))
    return 0


def _cmd_doctor(args) -> int:
    import torch

    from .config import load_config
    from .data import discover
    from .models import available_models, build_model

    cfg = load_config(args.config)
    index = discover(cfg.resolve_data_root(), cfg.dataset)
    model = build_model(cfg.model.name, cfg.model.params)
    params = sum(p.numel() for p in model.parameters())
    print(json.dumps({
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dataset": cfg.dataset,
        "n_samples": len(index.samples),
        "n_official_test": len(index.official_test_ids),
        "models_registered": available_models(),
        "model_params": params,
        "config_hash": cfg.config_hash(),
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="udgw", description="Retinal vessel segmentation experiment framework")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train one configuration (single-path fit)")
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="cap the loop for smoke runs (does not change the stored config)")
    p.add_argument("--device", default=None)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("eval", help="evaluate a checkpoint on a split")
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="best")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--role", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--protocol-dir", default=None)
    p.add_argument("--force-blind", action="store_true")
    p.add_argument("--device", default=None)
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("stats", help="paired per-image comparison of per-image CSVs")
    p.add_argument("--csv", nargs="+", required=True, help="label=path.csv or path.csv (label=stem)")
    p.add_argument("--metrics", default="f1,cl_dice,auc_roc")
    p.add_argument("--reference", default=None)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_stats)

    p = sub.add_parser("split", help="print the deterministic split for a configuration")
    p.add_argument("--config", required=True)
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("doctor", help="check data, environment and model for a configuration")
    p.add_argument("--config", required=True)
    p.set_defaults(func=_cmd_doctor)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # CLI boundary: report cleanly, non-zero exit
        print(f"error: {exc}", file=sys.stderr)
        if "--debug" in (argv if argv is not None else sys.argv):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
