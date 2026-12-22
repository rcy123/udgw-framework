"""Dataset splits, evaluation roles and the audit ledger.

Rules enforced here (all failures raise, never warn):

* train / validation / official-test sets are pairwise disjoint by image *and*
  by subject (subject grouping matters for CHASEDB1, where one subject owns a
  left and a right eye image).
* the official test set of a dataset is fixed by the dataset layout and must
  appear verbatim in ``Split.test_ids``.
* a dataset whose official test set has been looked at is permanently
  ``exploratory`` (registry is append-only in spirit: editing the JSON is a
  deliberate, reviewable act).
* a ``blind`` dataset may be evaluated once; every blind evaluation is written
  to an append-only ledger and a second evaluation is refused.

The registry and the ledger are plain JSON / JSONL files so that they can be
diffed and reviewed.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

ROLES = ("dev", "exploratory", "blind")


class ProtocolError(RuntimeError):
    """Raised when a protocol rule is violated."""


class SplitError(ProtocolError):
    """Raised when a split is malformed or leaks across partitions."""


class BlindReuseError(ProtocolError):
    """Raised when a blind test set is evaluated for a second time."""


# --------------------------------------------------------------------- samples
@dataclass(frozen=True)
class Sample:
    id: str
    subject: str
    image: str
    mask: str
    fov: str | None = None


# ----------------------------------------------------------------------- split
@dataclass
class Split:
    dataset: str
    strategy: str
    split_seed: int
    val_fraction: float
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "strategy": self.strategy,
            "split_seed": self.split_seed,
            "val_fraction": self.val_fraction,
            "train_ids": list(self.train_ids),
            "val_ids": list(self.val_ids),
            "test_ids": list(self.test_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Split":
        return cls(
            dataset=data["dataset"],
            strategy=data["strategy"],
            split_seed=int(data["split_seed"]),
            val_fraction=float(data["val_fraction"]),
            train_ids=list(data["train_ids"]),
            val_ids=list(data["val_ids"]),
            test_ids=list(data["test_ids"]),
        )

    def hash(self) -> str:
        return sha256_text(canonical_json(self.to_dict()))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _units(samples: list[Sample], strategy: str) -> dict[str, list[str]]:
    """Group development samples into the smallest unit that may cross a split."""
    groups: dict[str, list[str]] = {}
    for sample in samples:
        key = sample.subject if strategy == "subject" else sample.id
        groups.setdefault(key, []).append(sample.id)
    return groups


def make_split(
    dataset: str,
    samples: list[Sample],
    official_test_ids: list[str],
    *,
    strategy: str = "subject",
    val_fraction: float = 0.2,
    split_seed: int = 3407,
) -> Split:
    """Deterministically split the development pool into train / validation.

    The official test ids are copied verbatim from the dataset layout.  An
    empty development pool (a blind-only dataset such as HRF) yields empty
    train / validation lists and every sample in ``test_ids``.
    """
    if strategy not in ("image", "subject"):
        raise SplitError(f"unknown split strategy {strategy!r}")
    ids = [s.id for s in samples]
    if len(ids) != len(set(ids)):
        raise SplitError(f"{dataset}: duplicate sample ids in dataset index")
    official = set(official_test_ids)
    missing = official - set(ids)
    if missing:
        raise SplitError(f"{dataset}: official test ids not present in samples: {sorted(missing)}")

    dev = [s for s in samples if s.id not in official]
    if not dev:
        return Split(dataset=dataset, strategy=strategy, split_seed=split_seed,
                     val_fraction=val_fraction, train_ids=[], val_ids=[], test_ids=sorted(official))

    groups = _units(dev, strategy)
    keys = sorted(groups)
    if len(keys) < 2:
        raise SplitError(f"{dataset}: need at least two {strategy} units to hold out validation")
    rng = random.Random(split_seed)
    rng.shuffle(keys)
    n_val = max(1, round(len(keys) * val_fraction))
    n_val = min(n_val, len(keys) - 1)
    val_keys = set(keys[:n_val])
    val_ids = sorted(i for k in val_keys for i in groups[k])
    train_ids = sorted(i for k, v in groups.items() if k not in val_keys for i in v)
    return Split(dataset=dataset, strategy=strategy, split_seed=split_seed,
                 val_fraction=val_fraction, train_ids=train_ids, val_ids=val_ids,
                 test_ids=sorted(official))


def validate_split(split: Split, samples: list[Sample]) -> None:
    """Assert every disjointness / coverage rule; raise SplitError otherwise."""
    by_id = {s.id: s for s in samples}
    train, val, test = set(split.train_ids), set(split.val_ids), set(split.test_ids)
    for name, part in (("train", train), ("val", val), ("test", test)):
        unknown = part - set(by_id)
        if unknown:
            raise SplitError(f"unknown ids in {name}: {sorted(unknown)}")
    if len(train) != len(split.train_ids) or len(val) != len(split.val_ids) or len(test) != len(split.test_ids):
        raise SplitError("duplicate ids inside a partition")
    if train & val or train & test or val & test:
        raise SplitError("partitions overlap")
    covered = train | val | test
    if covered != set(by_id):
        raise SplitError(f"split does not cover every sample: missing {sorted(set(by_id) - covered)}")
    if split.strategy == "subject":
        subj = {
            name: {by_id[i].subject for i in part}
            for name, part in (("train", train), ("val", val), ("test", test))
        }
        if subj["train"] & subj["val"]:
            raise SplitError("subject leakage between train and validation")
        if subj["train"] & subj["test"] or subj["val"] & subj["test"]:
            raise SplitError("subject leakage into the official test set")
    if train and val and split.val_fraction > 0:
        pass  # both non-empty is expected for a development split
    elif val and not train:
        raise SplitError("validation set exists without any training data")


# -------------------------------------------------------------------- registry
DEFAULT_REGISTRY: dict = {
    "schema_version": 1,
    "note": (
        "Evaluation roles per dataset. 'exploratory' means the official test set has been "
        "looked at before the design was frozen and can never be a confirmatory evidence; "
        "'blind' means never evaluated and may be used exactly once; 'dev' means development "
        "data only. See reason/recorded_at for the audit trail."
    ),
    "datasets": {
        "DRIVE": {
            "role": "exploratory",
            "status": "probed",
            "recorded_at": "2026-09-12",
            "reason": "Official DRIVE test set was evaluated repeatedly before the protocol existed.",
        },
        "CHASEDB1": {
            "role": "exploratory",
            "status": "probed",
            "recorded_at": "2026-09-23",
            "reason": "Official CHASEDB1 test set was evaluated before the design was frozen.",
        },
        "STARE": {
            "role": "exploratory",
            "status": "probed",
            "recorded_at": "2026-09-23",
            "reason": "Official STARE test set was evaluated before the design was frozen.",
        },
        "HRF": {
            "role": "blind",
            "status": "clean",
            "recorded_at": None,
            "reason": "HRF has never been evaluated; reserved for a single blinded evaluation.",
        },
    },
}


class RoleRegistry:
    """Per-dataset evaluation role, loaded from a JSON file (default built in)."""

    def __init__(self, data: dict | None = None):
        self.data = json.loads(json.dumps(data if data is not None else DEFAULT_REGISTRY))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RoleRegistry":
        if path is None or not Path(path).exists():
            return cls()
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def role(self, dataset: str) -> str:
        entry = self.data.get("datasets", {}).get(dataset)
        if entry is None:
            return "dev"
        role = entry.get("role", "dev")
        if role not in ROLES:
            raise ProtocolError(f"registry: invalid role {role!r} for {dataset}")
        return role

    def resolve_role(self, dataset: str, split_name: str, requested: str | None = None) -> str:
        """Return the effective role for an evaluation, refusing escalation.

        * validation split -> always ``dev`` (development data, used for selection)
        * test split -> the dataset's role in the registry (``exploratory`` for a
          probed set, ``blind`` for a never-touched set, ``dev`` if unregistered)
        """
        if split_name not in ("val", "test"):
            raise ProtocolError(f"unknown split {split_name!r}")
        if requested is not None and requested not in ROLES:
            raise ProtocolError(f"requested role must be one of {ROLES}")
        base = self.role(dataset)
        if base == "blind" and split_name == "val":
            raise ProtocolError(f"{dataset} is blind: its images must not be used for validation/selection")
        if split_name == "val":
            if requested not in (None, "dev"):
                raise ProtocolError("the validation split is development data; role must be 'dev'")
            return "dev"
        # test split
        if requested is None:
            return base
        if requested != base:
            raise ProtocolError(
                f"cannot relabel {dataset}: registry says {base!r}, requested {requested!r}"
            )
        return base


# ---------------------------------------------------------------------- ledger
class EvaluationLedger:
    """Append-only JSONL audit trail of evaluations (one record per evaluation)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def has_blind(self, dataset: str) -> bool:
        return any(r.get("role") == "blind" and r.get("dataset") == dataset for r in self.records())

    def append(self, record: dict) -> None:
        record = dict(record)
        record.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(canonical_json(record) + "\n")
