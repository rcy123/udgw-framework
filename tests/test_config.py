import json

import pytest

from udgw.config import ConfigError, RunConfig, load_config


def test_default_config_roundtrip_and_hash():
    cfg = RunConfig()
    cfg.validate()
    again = RunConfig.from_dict(cfg.to_dict())
    assert again.config_hash() == cfg.config_hash()
    changed = RunConfig.from_dict(cfg.to_dict())
    changed.seed += 1
    assert changed.config_hash() != cfg.config_hash()


def test_unknown_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        RunConfig.from_dict({"name": "x", "typo_field": 1})


def test_unknown_nested_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        RunConfig.from_dict({"train": {"epochs": 3, "batchsize": 8}})


def test_validation_rejects_bad_values():
    bad = RunConfig.from_dict({"train": {"patches_per_epoch": 10, "batch_size": 4, "grad_accum": 2}})
    with pytest.raises(ConfigError, match="divisible"):
        bad.validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"select": {"threshold": 1.5}}).validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"dataset": "LISA"}).validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"split": {"val_fraction": 0.0}}).validate()


def test_load_config_from_file(tmp_path):
    cfg = RunConfig(name="from_file")
    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = load_config(path)
    assert loaded == cfg
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigError, match="not found"):
        load_config(missing)


def test_load_config_bad_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(path)


def test_config_factory_is_valid(config_factory):
    cfg = RunConfig.from_dict(config_factory())
    cfg.validate()
    assert json.dumps(cfg.to_dict())[:1] == "{"
