import pytest

from udgw.protocol import (
    BlindReuseError, EvaluationLedger, ProtocolError, RoleRegistry, Sample, Split,
    SplitError, make_split, validate_split,
)


def _fake_samples(n=10):
    return [Sample(id=f"img{i:02d}", subject=f"sub{i // 2:02d}", image="a", mask="b") for i in range(n)]


def test_make_split_is_deterministic_and_disjoint():
    samples = _fake_samples(10)
    official = ["img90", "img91"]
    samples += [Sample(id=i, subject=i, image="a", mask="b") for i in official]
    a = make_split("DRIVE", samples, official, strategy="subject", val_fraction=0.2, split_seed=7)
    b = make_split("DRIVE", samples, official, strategy="subject", val_fraction=0.2, split_seed=7)
    assert a.to_dict() == b.to_dict()
    assert a.hash() == b.hash()
    validate_split(a, samples)
    assert set(a.test_ids) == set(official)
    assert set(a.train_ids) & set(a.val_ids) == set()
    assert len(a.val_ids) == 2  # 5 subjects * 0.2 -> 1 subject -> 2 eye images
    hashes = {
        make_split("DRIVE", samples, official, strategy="subject", val_fraction=0.2, split_seed=s).hash()
        for s in range(8)
    }
    assert len(hashes) > 1


def test_subject_strategy_keeps_eyes_together():
    samples = [Sample(id=f"Image_{i:02d}{eye}", subject=f"{i:02d}", image="a", mask="b")
               for i in range(1, 7) for eye in ("L", "R")]
    official = ["Image_11L", "Image_11R"]
    samples += [Sample(id=i, subject="11", image="a", mask="b") for i in official]
    split = make_split("CHASEDB1", samples, official, strategy="subject", val_fraction=0.5, split_seed=3)
    validate_split(split, samples)
    val_subjects = {s.subject for s in samples if s.id in set(split.val_ids)}
    train_subjects = {s.subject for s in samples if s.id in set(split.train_ids)}
    assert val_subjects & train_subjects == set()

    # a split that puts one eye of a subject in validation and the other in train leaks:
    # craft it explicitly (the maker itself keeps subjects whole)
    subj = sorted(train_subjects)[0]
    moved = next(s.id for s in samples if s.subject == subj)
    leaky = Split.from_dict({
        **split.to_dict(),
        "train_ids": [i for i in split.train_ids if i != moved],
        "val_ids": split.val_ids + [moved],
    })
    with pytest.raises(SplitError, match="subject leakage"):
        validate_split(leaky, samples)


def test_validate_split_detects_overlap_and_missing_ids():
    samples = _fake_samples(6)
    split = make_split("DRIVE", samples, [], strategy="image", val_fraction=0.34, split_seed=1)
    validate_split(split, samples)
    leaky = Split.from_dict({**split.to_dict(), "val_ids": split.val_ids + [split.train_ids[0]]})
    with pytest.raises(SplitError, match="overlap"):
        validate_split(leaky, samples)
    missing = Split.from_dict({**split.to_dict(), "train_ids": split.train_ids[1:]})
    with pytest.raises(SplitError, match="does not cover"):
        validate_split(missing, samples)


def test_blind_only_dataset_has_empty_development_part():
    samples = _fake_samples(3)
    split = make_split("HRF", samples, [s.id for s in samples], strategy="subject", val_fraction=0.2, split_seed=1)
    assert split.train_ids == [] and split.val_ids == []
    assert sorted(split.test_ids) == sorted(s.id for s in samples)


def test_registry_roles_refuse_escalation():
    reg = RoleRegistry()
    assert reg.role("DRIVE") == "exploratory"
    assert reg.role("HRF") == "blind"
    assert reg.role("NEWDATASET") == "dev"
    assert reg.resolve_role("DRIVE", "test") == "exploratory"
    assert reg.resolve_role("DRIVE", "val") == "dev"
    with pytest.raises(ProtocolError):
        reg.resolve_role("DRIVE", "test", "blind")
    with pytest.raises(ProtocolError):
        reg.resolve_role("DRIVE", "test", "dev")
    with pytest.raises(ProtocolError):
        reg.resolve_role("HRF", "val")
    assert reg.resolve_role("HRF", "test") == "blind"
    with pytest.raises(ProtocolError):
        reg.resolve_role("HRF", "test", "dev")


def test_registry_roundtrip_file(tmp_path):
    path = tmp_path / "registry.json"
    RoleRegistry().save(path)
    loaded = RoleRegistry.load(path)
    assert loaded.role("STARE") == "exploratory"
    default = RoleRegistry.load(tmp_path / "missing.json")
    assert default.role("DRIVE") == "exploratory"


def test_ledger_records_and_blind_detection(tmp_path):
    ledger = EvaluationLedger(tmp_path / "ledger.jsonl")
    assert ledger.records() == []
    assert not ledger.has_blind("HRF")
    ledger.append({"kind": "evaluation", "dataset": "HRF", "role": "blind", "n": 45})
    ledger.append({"kind": "evaluation", "dataset": "DRIVE", "role": "exploratory"})
    assert ledger.has_blind("HRF")
    assert not ledger.has_blind("DRIVE")
    records = ledger.records()
    assert len(records) == 2
    assert all("timestamp" in r for r in records)
    assert issubclass(BlindReuseError, ProtocolError)


def test_split_from_dict_roundtrip():
    samples = _fake_samples(5)
    split = make_split("DRIVE", samples, [], strategy="image", val_fraction=0.4, split_seed=2)
    again = Split.from_dict(split.to_dict())
    assert again.to_dict() == split.to_dict()
    assert again.hash() == split.hash()
