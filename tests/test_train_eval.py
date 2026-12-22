import json

import pytest

from udgw.config import ConfigError, RunConfig
from udgw.evaluate import EvaluationError, evaluate_run
from udgw.protocol import EvaluationLedger, ProtocolError
from udgw.train import fit

_VOLATILE = {"seconds"}


def _strip(records):
    return [{k: v for k, v in r.items() if k not in _VOLATILE} for r in records]


def test_fit_artifacts_and_reproducibility(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory())
    cfg.validate()
    run_a = tmp_path / "A"
    res_a = fit(cfg, run_dir=run_a, device="cpu")
    run_b = tmp_path / "B"
    res_b = fit(cfg, run_dir=run_b, device="cpu")

    for name in ("split.json", "preprocess.json", "history.jsonl", "latest.pt", "best.pt", "summary.json"):
        assert (run_a / name).exists(), name
    assert len(res_a["history"]) == 2
    assert _strip(res_a["history"]) == _strip(res_b["history"])
    assert res_a["best"] == res_b["best"]
    assert res_a["best"]["epoch"] in (1, 2)
    assert res_a["best"]["metric"] == "macro_auc"

    split_doc = json.loads((run_a / "split.json").read_text(encoding="utf-8"))
    assert split_doc["hash"]
    assert len(split_doc["train_ids"]) + len(split_doc["val_ids"]) + len(split_doc["test_ids"]) == 8

    import torch

    ck = torch.load(run_a / "best.pt", map_location="cpu", weights_only=False)
    assert ck["config_hash"] == cfg.config_hash()
    assert ck["split"]["hash"] == split_doc["hash"]
    assert set(ck["model_state"]) and ck["epoch"] in (1, 2)
    assert ck["selection"]["threshold"] == 0.5


def test_resume_is_bitwise_consistent(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory())
    full_dir = tmp_path / "full"
    full = fit(cfg, run_dir=full_dir, device="cpu")

    part_dir = tmp_path / "part"
    part1 = fit(cfg, run_dir=part_dir, device="cpu", max_epochs=1)
    assert len(part1["history"]) == 1
    part2 = fit(cfg, run_dir=part_dir, resume=True, device="cpu")
    assert len(part2["history"]) == 2
    assert _strip(part2["history"])[1] == _strip(full["history"])[1]

    # changing the config between runs must be refused on resume
    changed = RunConfig.from_dict(config_factory())
    changed.optim.lr = 5e-4
    with pytest.raises(ConfigError, match="resume config differs"):
        fit(changed, run_dir=part_dir, resume=True, device="cpu")
    with pytest.raises(ConfigError, match="does not exist"):
        fit(cfg, run_dir=tmp_path / "missing", resume=True, device="cpu")


def test_evaluate_writes_per_image_csv_and_ledger(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory())
    run_dir = tmp_path / "run"
    fit(cfg, run_dir=run_dir, device="cpu")
    proto = tmp_path / "protocol"
    out = tmp_path / "eval_out"

    res = evaluate_run(run_dir, checkpoint="best", split="test", device="cpu",
                       out_dir=out, protocol_dir=proto)
    assert res["role"] == "exploratory"
    assert res["n_images"] == 2
    assert (out / "per_image_test.csv").exists()
    rows = (out / "per_image_test.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3
    assert "f1" in rows[0] and "cl_dice" in rows[0] and "hd95" in rows[0]
    assert "mean" in res["metrics"]["f1"]
    ledger = EvaluationLedger(proto / "evaluation_ledger.jsonl")
    records = ledger.records()
    assert len(records) == 1
    assert records[0]["role"] == "exploratory" and records[0]["dataset"] == "DRIVE"

    val_res = evaluate_run(run_dir, checkpoint="latest", split="val", device="cpu",
                           out_dir=out, protocol_dir=proto)
    assert val_res["role"] == "dev"
    assert len(EvaluationLedger(proto / "evaluation_ledger.jsonl").records()) == 2

    with pytest.raises(ProtocolError):
        evaluate_run(run_dir, checkpoint="best", split="test", role="blind", device="cpu",
                     out_dir=out, protocol_dir=proto)
    with pytest.raises(EvaluationError, match="checkpoint not found"):
        evaluate_run(run_dir, checkpoint="nope", split="test", device="cpu",
                     out_dir=out, protocol_dir=proto)


def test_ema_dice_loss_and_short_schedule(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory(
        loss={"name": "bce_dice", "dice_weight": 1.0},
        train={"epochs": 1, "patches_per_epoch": 4, "batch_size": 2, "grad_accum": 2, "ema_decay": 0.9},
        schedule={"name": "cosine", "unit": "epoch", "eta_min": 1e-5, "warmup_updates": 0},
        select={"metric": "macro_f1"},
    ))
    cfg.validate()
    run_dir = tmp_path / "ema_run"
    res = fit(cfg, run_dir=run_dir, device="cpu")
    assert len(res["history"]) == 1
    import torch

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ck["ema_state"] is not None
    assert ck["best"]["metric"] == "macro_f1"
    # weights used for evaluation are the EMA weights
    assert all(torch.equal(ck["model_state"][k], ck["ema_state"][k]) for k in ck["model_state"])
