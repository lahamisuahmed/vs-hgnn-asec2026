from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .benchmarks import (
    load_benchmark_records,
    load_etherscan_records,
    load_messiq_records,
    load_smartbugs_records,
    load_solidifi_records,
    zero_labels,
)
from .graph_builder import GraphBuilder
from .leakage import (
    DEFAULT_JACCARD_THRESHOLD,
    AuditResult,
    audit_near_duplicates,
    strict_filter,
)
from .types import ContractRecord, VULNERABILITY_TYPES


def _json_dumps(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, default=str)


def _hash_payload(payload: object) -> str:
    return hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()


def _record_key(record: ContractRecord) -> tuple[str, str]:
    return (record.contract_id, record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest())


def _split_bucket(record: ContractRecord) -> int:
    return int(any(record.labels.values()))


def _compute_support_flags(test: Sequence[ContractRecord]) -> Dict[str, Dict[str, object]]:
    """Return per-class support flags for the test split.

    Each class is classified as:
    - ``excluded_zero_support``: 0 positives in test — class should be excluded
      from evaluation entirely.
    - ``low_support``: 1–4 positives in test — metrics are unreliable; results
      should be interpreted with caution.
    - ``included``: 5 or more positives in test — sufficient for reliable
      per-class evaluation.

    The returned dict has the form::

        {
            "reentrancy": {
                "status": "included",
                "test_positives": 12,
                "caveat": null
            },
            "front_running": {
                "status": "excluded_zero_support",
                "test_positives": 0,
                "caveat": "No positive examples in test split; class excluded from macro F1."
            },
            ...
        }
    """
    from collections import Counter

    positive_counts: Counter[str] = Counter()
    for record in test:
        for vuln_class, value in record.labels.items():
            if value:
                positive_counts[vuln_class] += 1

    flags: Dict[str, Dict[str, object]] = {}
    for vuln_class in VULNERABILITY_TYPES:
        n = int(positive_counts.get(vuln_class, 0))
        if n == 0:
            flags[vuln_class] = {
                "status": "excluded_zero_support",
                "test_positives": n,
                "caveat": (
                    "No positive examples in test split; class excluded from macro F1."
                ),
            }
        elif n < 5:
            flags[vuln_class] = {
                "status": "low_support",
                "test_positives": n,
                "caveat": (
                    f"Only {n} positive example(s) in test split; per-class metrics "
                    "are unreliable and should be interpreted with caution."
                ),
            }
        else:
            flags[vuln_class] = {
                "status": "included",
                "test_positives": n,
                "caveat": None,
            }
    return flags


class DatasetManager:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_dir = self.root / "raw"
        self.processed_dir = self.root / "processed"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_demo_records(self) -> List[ContractRecord]:
        demo_dir = self.root / "demo"
        labels_path = demo_dir / "labels.json"
        labels_data = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
        records: List[ContractRecord] = []
        for sol_file in sorted(demo_dir.glob("*.sol")):
            labels = labels_data.get(sol_file.name, zero_labels())
            records.append(
                ContractRecord(
                    contract_id=sol_file.stem,
                    source_code=sol_file.read_text(encoding="utf-8"),
                    labels=labels,
                    source_path=str(sol_file),
                    dataset_name="demo",
                    metadata={"dataset_name": "demo", "label_kind": "legacy_demo"},
                )
            )
        return sorted(records, key=_record_key)

    def load_records(
        self,
        dataset_name: str,
        raw_path: str | Path | None = None,
        *,
        allow_network: bool = False,
        api_key: str | None = None,
    ) -> List[ContractRecord]:
        dataset_name = dataset_name.lower().strip()
        if dataset_name == "smartbugs":
            raw_path = raw_path or self.raw_dir / "smartbugs"
            return load_smartbugs_records(raw_path)
        if dataset_name == "solidifi":
            raw_path = raw_path or self.raw_dir / "solidifi"
            return load_solidifi_records(raw_path)
        if dataset_name == "messiq":
            raw_path = raw_path or self.raw_dir / "messiq"
            return load_messiq_records(raw_path)
        if dataset_name == "etherscan":
            raw_path = raw_path or self.raw_dir / "etherscan"
            return load_etherscan_records(raw_path, allow_network=allow_network, api_key=api_key)
        if dataset_name == "demo":
            return self.load_demo_records()
        return load_benchmark_records(raw_path, dataset_name=dataset_name, strict_labels=False)

    def split_records(
        self,
        records: Sequence[ContractRecord],
        test_ratio: float = 0.2,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> tuple[List[ContractRecord], List[ContractRecord], List[ContractRecord]]:
        if not records:
            raise ValueError("No records available for splitting")

        ordered = sorted(records, key=_record_key)
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        for record in ordered:
            if record.contract_id in seen_ids:
                raise ValueError(f"Duplicate contract_id detected: {record.contract_id}")
            source_hash = record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()
            if source_hash in seen_hashes:
                raise ValueError(f"Duplicate source hash detected for contract_id={record.contract_id}")
            seen_ids.add(record.contract_id)
            seen_hashes.add(source_hash)

        stratify = [_split_bucket(record) for record in ordered]
        class_counts = {0: stratify.count(0), 1: stratify.count(1)}
        use_stratify = len(ordered) >= 4 and min(class_counts.values()) >= 2
        split_kwargs: Dict[str, object] = {"random_state": seed, "shuffle": True}
        if use_stratify:
            split_kwargs["stratify"] = stratify
        train_val, test = train_test_split(ordered, test_size=test_ratio, **split_kwargs)

        stratify_tv = [_split_bucket(record) for record in train_val]
        tv_counts = {0: stratify_tv.count(0), 1: stratify_tv.count(1)}
        use_stratify_tv = len(train_val) >= 4 and min(tv_counts.values()) >= 2
        split_kwargs_tv: Dict[str, object] = {"random_state": seed, "shuffle": True}
        if use_stratify_tv:
            split_kwargs_tv["stratify"] = stratify_tv
        train, val = train_test_split(train_val, test_size=val_ratio / (1 - test_ratio), **split_kwargs_tv)

        train = sorted(train, key=_record_key)
        val = sorted(val, key=_record_key)
        test = sorted(test, key=_record_key)
        self.validate_split_integrity(train, val, test)
        return train, val, test

    def validate_split_integrity(
        self,
        train: Sequence[ContractRecord],
        val: Sequence[ContractRecord],
        test: Sequence[ContractRecord],
    ) -> None:
        split_map = {"train": train, "val": val, "test": test}
        seen_ids: Dict[str, str] = {}
        seen_hashes: Dict[str, str] = {}
        for split_name, records in split_map.items():
            if not records:
                raise ValueError(f"{split_name} split is empty")
            for record in records:
                if record.contract_id in seen_ids:
                    raise ValueError(
                        f"Split leakage detected for contract_id={record.contract_id} between {seen_ids[record.contract_id]} and {split_name}"
                    )
                source_hash = record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()
                if source_hash in seen_hashes:
                    raise ValueError(
                        f"Split leakage detected for source_hash={source_hash[:12]} between {seen_hashes[source_hash]} and {split_name}"
                    )
                seen_ids[record.contract_id] = split_name
                seen_hashes[source_hash] = split_name

    def write_split_manifest(
        self,
        output_dir: str | Path,
        dataset_name: str,
        train: Sequence[ContractRecord],
        val: Sequence[ContractRecord],
        test: Sequence[ContractRecord],
    ) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        support_flags = _compute_support_flags(test)
        manifest = {
            "dataset_name": dataset_name,
            "splits": {
                "train": [self._record_manifest_payload(r) for r in train],
                "val": [self._record_manifest_payload(r) for r in val],
                "test": [self._record_manifest_payload(r) for r in test],
            },
            "support_flags": support_flags,
        }
        manifest_path = out / "split_manifest.json"
        manifest_path.write_text(_json_dumps(manifest), encoding="utf-8")
        return manifest_path

    def audit_split_leakage(
        self,
        train: Sequence[ContractRecord],
        val: Sequence[ContractRecord],
        test: Sequence[ContractRecord],
        *,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    ) -> Dict[str, AuditResult]:
        """Audit val and test pools for near-duplicates against the train pool."""
        return {
            "val_vs_train": audit_near_duplicates(train, val, jaccard_threshold=jaccard_threshold),
            "test_vs_train": audit_near_duplicates(train, test, jaccard_threshold=jaccard_threshold),
        }

    def write_strict_split_manifest(
        self,
        output_dir: str | Path,
        dataset_name: str,
        train: Sequence[ContractRecord],
        val: Sequence[ContractRecord],
        test: Sequence[ContractRecord],
        *,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
        train_dataset_name: str | None = None,
        eval_dataset_name: str | None = None,
        filename: str = "split_manifest.json",
    ) -> Dict[str, object]:
        """Write a strict-split manifest with near-duplicate eval records removed.

        The training pool is preserved; val/test records that are near-duplicates
        of any training record are dropped and recorded under ``removed``.
        """
        audit = self.audit_split_leakage(train, val, test, jaccard_threshold=jaccard_threshold)
        strict_val, removed_val = strict_filter(train, val, audit["val_vs_train"])
        strict_test, removed_test = strict_filter(train, test, audit["test_vs_train"])

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dataset_name": dataset_name,
            "split_type": "strict_near_duplicate_removed",
            "train_dataset": train_dataset_name or dataset_name,
            "eval_dataset": eval_dataset_name or dataset_name,
            "jaccard_threshold": jaccard_threshold,
            "audit": {
                "val_vs_train": audit["val_vs_train"].summary(),
                "test_vs_train": audit["test_vs_train"].summary(),
            },
            "removed": {"val": removed_val, "test": removed_test},
            "sizes": {
                "train": len(train),
                "val_original": len(val),
                "val_strict": len(strict_val),
                "test_original": len(test),
                "test_strict": len(strict_test),
            },
            "splits": {
                "train": [self._record_manifest_ref(r) for r in train],
                "val": [self._record_manifest_ref(r) for r in strict_val],
                "test": [self._record_manifest_ref(r) for r in strict_test],
            },
            "support_flags": _compute_support_flags(strict_test),
        }
        manifest_path = out / filename
        manifest_path.write_text(_json_dumps(manifest), encoding="utf-8")
        return {
            "manifest_path": manifest_path,
            "audit": audit,
            "strict_val": strict_val,
            "strict_test": strict_test,
            "removed": {"val": removed_val, "test": removed_test},
        }

    def _record_manifest_payload(self, record: ContractRecord) -> Dict[str, object]:
        payload = asdict(record)
        payload["labels"] = dict(record.labels)
        payload["metadata"] = dict(record.metadata)
        return payload

    def _record_manifest_ref(self, record: ContractRecord) -> Dict[str, object]:
        """Lean split entry: identifies a record without embedding its source."""
        source_hash = record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()
        return {
            "contract_id": record.contract_id,
            "source_hash": source_hash,
            "dataset_name": record.dataset_name,
            "labels": dict(record.labels),
            "source_path": record.source_path,
        }

    def _apply_frozen_split(self, dataset_name, seed, train_r, val_r, test_r, frozen_split):
        """Restrict a computed split to a frozen list of contract ids (Sept 2026).

        The corpus of a run is the set of selected contracts that compiled into graphs, and which contracts compile
        depends on the solc versions present on the machine that built the graph pool: the pool used for the
        reference seed-42 run (ten static binaries) compiled 21,518 of the 22,060 selected wild contracts, a later
        pool built with 41 versions compiles 21,863. So that every machine scores the same contracts, a frozen split
        file lists the contract ids of each split; records not listed are dropped, and a listed record follows the
        split the file gives it when the run uses the file's seed; for another seed only the corpus (the union of the
        listed ids) is frozen and the run's own seeded split is kept. The file is chosen by the ``frozen_split``
        argument (``data.frozen_split`` in the configs) or the ``VSAGNN_FROZEN_SPLIT`` variable, and is ignored, with
        a log line, when its ``dataset_name`` is not the dataset being prepared."""
        import logging
        log = logging.getLogger(__name__)
        path = frozen_split or os.environ.get("VSAGNN_FROZEN_SPLIT", "").strip()
        if not path:
            return train_r, val_r, test_r
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"frozen split file not found: {path}")
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen.get("dataset_name") != dataset_name:
            log.info("frozen split %s is for dataset '%s'; preparing '%s' without it", path, frozen.get("dataset_name"), dataset_name)
            return train_r, val_r, test_r
        listed = {cid: name for name in ("train", "val", "test") for cid in frozen["splits"][name]}
        computed = {r.contract_id: name for name, part in (("train", train_r), ("val", val_r), ("test", test_r)) for r in part}
        same_seed = frozen.get("seed") is None or int(frozen["seed"]) == int(seed)
        # Same seed: the file's assignment is used (it is the seeded assignment restricted to the corpus). Another seed:
        # only the corpus is frozen; the records keep the assignment of this run's seeded split over all records, which
        # is how the seed-1 to seed-3 runs were split (split first, compile failures dropped afterwards).
        assign = listed if same_seed else {cid: computed[cid] for cid in listed if cid in computed}
        out = {"train": [], "val": [], "test": []}
        moved = 0
        for r in train_r + val_r + test_r:
            name = assign.get(r.contract_id)
            if name is None:
                continue
            if computed[r.contract_id] != name:
                moved += 1
            out[name].append(r)
        kept = sum(len(v) for v in out.values())
        log.info("frozen corpus %s (%s): train %d, val %d, test %d kept of %d listed ids (%d absent from the manifest, %d moved "
                 "from the seeded assignment); %d unlisted records dropped",
                 path.name, "frozen assignment" if same_seed else f"corpus only, split by seed {seed}",
                 len(out["train"]), len(out["val"]), len(out["test"]), len(listed), len(listed) - kept, moved, len(computed) - kept)
        return (sorted(out["train"], key=_record_key), sorted(out["val"], key=_record_key), sorted(out["test"], key=_record_key))

    def prepare_benchmark(
        self,
        dataset_name: str,
        raw_path: str | Path | None,
        output_dir: str | Path,
        *,
        test_ratio: float,
        val_ratio: float,
        seed: int,
        graph_builder: GraphBuilder | None = None,
        allow_network: bool = False,
        api_key: str | None = None,
        frozen_split: str | Path | None = None,
    ) -> dict:
        records = self.load_records(dataset_name, raw_path, allow_network=allow_network, api_key=api_key)
        if not records:
            raise FileNotFoundError(f"No records found for dataset '{dataset_name}'")
        pin = os.environ.get("VSAGNN_PIN_SPLIT", "").strip()
        if pin:
            # Pinned split (optimisation stage, Sept 2026): records that also belong to another
            # dataset keep the train/val/test assignment they have in that dataset's split, so a
            # model trained on the combined corpus can be compared fairly with the reference
            # model on exactly the reference's held-out contracts. Format: "<dataset>:<raw_path>:<seed>".
            pin_name, pin_raw, pin_seed = pin.split(":")
            key = lambda r: r.source_hash or hashlib.sha256(r.source_code.encode("utf-8")).hexdigest()
            cache = self.processed_dir / f"pin_{pin_name}_{pin_seed}_{test_ratio}_{val_ratio}.json"
            if cache.exists():
                assign = json.loads(cache.read_text(encoding="utf-8"))
            else:
                pin_records = self.load_records(pin_name, pin_raw, allow_network=allow_network, api_key=api_key)
                pin_tr, pin_va, pin_te = self.split_records(pin_records, test_ratio=test_ratio, val_ratio=val_ratio, seed=int(pin_seed))
                assign = {}
                for name, part in (("train", pin_tr), ("val", pin_va), ("test", pin_te)):
                    for r in part:
                        assign[key(r)] = name
                cache.write_text(json.dumps(assign), encoding="utf-8")
            pinned = {"train": [], "val": [], "test": []}
            rest = []
            for r in records:
                k = key(r)
                if k in assign:
                    pinned[assign[k]].append(r)
                else:
                    rest.append(r)
            if rest:
                r_tr, r_va, r_te = self.split_records(rest, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
            else:
                r_tr, r_va, r_te = [], [], []
            train_r = sorted(pinned["train"] + list(r_tr), key=_record_key)
            val_r = sorted(pinned["val"] + list(r_va), key=_record_key)
            test_r = sorted(pinned["test"] + list(r_te), key=_record_key)
            import logging
            logging.getLogger(__name__).info("pinned split from %s (seed %s): %d pinned, %d split with seed %s", pin_name, pin_seed, len(records) - len(rest), len(rest), seed)
        else:
            train_r, val_r, test_r = self.split_records(records, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
        train_r, val_r, test_r = self._apply_frozen_split(dataset_name, seed, train_r, val_r, test_r, frozen_split)
        manifest_path = self.write_split_manifest(output_dir, dataset_name, train_r, val_r, test_r)
        builder = graph_builder or GraphBuilder()
        dataset_roots = {
            "train": Path(output_dir) / dataset_name / "train",
            "val": Path(output_dir) / dataset_name / "val",
            "test": Path(output_dir) / dataset_name / "test",
        }
        datasets = {
            "train": ContractDataset(dataset_roots["train"], train_r, graph_builder=builder, dataset_name=dataset_name, split_name="train"),
            "val": ContractDataset(dataset_roots["val"], val_r, graph_builder=builder, dataset_name=dataset_name, split_name="val"),
            "test": ContractDataset(dataset_roots["test"], test_r, graph_builder=builder, dataset_name=dataset_name, split_name="test"),
        }
        return {
            "dataset_name": dataset_name,
            "records": {"train": train_r, "val": val_r, "test": test_r},
            "datasets": datasets,
            "manifest_path": manifest_path,
        }


_FORK_DATASET = None

GENERATIONS = ["0.4", "0.5", "0.6", "0.7", "0.8", "unknown"]


def _generation_of(version: str | None) -> str:
    if not version:
        return "unknown"
    parts = str(version).lstrip("v^~>=<").split(".")
    try:
        g = f"{int(parts[0])}.{int(parts[1])}"
    except (ValueError, IndexError):
        return "unknown"
    return g if g in GENERATIONS else "unknown"


def generation_one_hot(gen: str | None) -> torch.Tensor:
    g = gen if gen in GENERATIONS else "unknown"
    v = torch.zeros(1, len(GENERATIONS), dtype=torch.float)
    v[0, GENERATIONS.index(g)] = 1.0
    return v


def _build_index_in_fork(index: int):
    ds = _FORK_DATASET
    return ds._build_one(index, ds.records[index])


class ContractDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        records: Sequence[ContractRecord],
        graph_builder: GraphBuilder | None = None,
        *,
        dataset_name: str | None = None,
        split_name: str | None = None,
        cache: bool = True,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.records = list(sorted(records, key=_record_key))
        self.graph_builder = graph_builder or GraphBuilder()
        self.dataset_name = dataset_name or (self.records[0].dataset_name if self.records else "benchmark")
        self.split_name = split_name or (self.records[0].split if self.records else None)
        self.cache = cache
        self.processed_dir = self.root / "processed"
        self.graph_dir = self.processed_dir / "graphs"
        self.manifest_path = self.processed_dir / "manifest.json"
        self.index_path = self.processed_dir / "index.json"
        # Shared graph pool: one .pt per (builder schema, contract source hash), reused by every
        # dataset/split that contains that contract. Splits only *point* at pool files, so
        # re-splitting (e.g. a strict near-duplicate-free split) costs no graph rebuilding.
        pool_root = Path(os.environ.get("VSAGNN_GRAPH_POOL", "")) if os.environ.get("VSAGNN_GRAPH_POOL") else self.root.parents[1] / "_graph_pool"
        self.pool_dir = pool_root / _hash_payload(self.graph_builder.fingerprint())[:12]
        self._graph_paths: List[Path] = []
        self._items: List[Dict[str, object]] = []
        if self.cache:
            self._ensure_cache()
        else:
            self._graph_paths = []

    @property
    def processed_paths(self) -> List[str]:
        return [str(path) for path in self._graph_paths]

    def _cache_payload(self) -> Dict[str, object]:
        return {
            "dataset_name": self.dataset_name,
            "split_name": self.split_name,
            "graph_builder": self.graph_builder.fingerprint(),
            "records": [self._record_signature(record) for record in self.records],
        }

    def _record_signature(self, record: ContractRecord) -> Dict[str, object]:
        return {
            "contract_id": record.contract_id,
            "source_hash": record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest(),
            "labels": dict(record.labels),
            "compiler_version": record.compiler_version,
            "source_path": record.source_path,
            "chain": record.chain,
            "split": record.split,
            "metadata": dict(record.metadata),
        }

    def _signature(self) -> str:
        return _hash_payload(self._cache_payload())

    def _ensure_cache(self) -> None:
        signature = self._signature()
        if self.manifest_path.exists() and self.index_path.exists():
            try:
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                manifest = None
                index = None
            if manifest and index and manifest.get("signature") == signature:
                graph_paths = [Path(item["path"]) for item in index.get("items", [])]
                if graph_paths and all(path.exists() for path in graph_paths):
                    self._graph_paths = graph_paths
                    self._items = list(index.get("items", []))
                    return

        self._rebuild_cache(signature)

    def _build_one(self, index: int, record: ContractRecord):
        """Build + save one graph; returns an index item or None. Safe to run in a worker process."""
        source_hash = record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()
        item = {
            "contract_id": record.contract_id,
            "source_hash": source_hash,
            "split": self.split_name or record.split or "",
            "labels": record.labels,
            "metadata": record.metadata,
        }
        pool_path = self.pool_dir / f"{source_hash}.pt"
        legacy_path = self.graph_dir / f"{index:05d}_{record.contract_id}_{source_hash[:12]}.pt"
        failed_marker = self.pool_dir / f"{source_hash}.failed"
        if os.environ.get("VSAGNN_RESUME", "1") != "0":
            if pool_path.exists():
                return {**item, "path": str(pool_path)}
            if failed_marker.exists():
                return None  # known compile failure for this builder schema: don't retry every re-split
            if legacy_path.exists():
                # Graph built by an older per-split layout (or an interrupted run): adopt it into the pool.
                pool_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(legacy_path, pool_path)  # no extra disk; falls back to a copy
                except OSError:
                    shutil.copy2(legacy_path, pool_path)
                return {**item, "path": str(pool_path)}
        data = self.graph_builder.build(record)
        if data is None:
            failed_marker.parent.mkdir(parents=True, exist_ok=True)
            failed_marker.write_text(record.contract_id)
            return None
        path = pool_path
        path.parent.mkdir(parents=True, exist_ok=True)
        data.contract_id = record.contract_id
        data.dataset_name = self.dataset_name
        data.split = self.split_name or record.split or ""
        data.source_path = record.source_path or ""
        data.source_hash = record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()
        data.record_metadata = json.dumps(dict(record.metadata), default=str, sort_keys=True)
        data.labels = dict(record.labels)
        torch.save(data, path)
        return {**item, "path": str(path)}

    def _adopt_existing_graphs(self) -> int:
        """Link graphs recorded in any existing split index (old per-split layout, or other
        datasets/splits) into the pool, keyed by source hash. Cheap: reads index.json files only."""
        adopted = 0
        artifacts_root = self.pool_dir.parents[1]
        for index_file in artifacts_root.glob("*/*/processed/index.json"):
            try:
                items = json.loads(index_file.read_text(encoding="utf-8")).get("items", [])
            except (OSError, json.JSONDecodeError):
                continue
            for it in items:
                src = Path(it.get("path", ""))
                h = it.get("source_hash")
                if not h or not src.exists() or src.parent == self.pool_dir:
                    continue
                dst = self.pool_dir / f"{h}.pt"
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
                adopted += 1
        return adopted

    def _rebuild_cache(self, signature: str) -> None:
        adopted = self._adopt_existing_graphs()
        if adopted:
            import logging
            logging.getLogger(__name__).info("adopted %d existing graphs into the pool %s", adopted, self.pool_dir)
        if self.processed_dir.exists() and os.environ.get("VSAGNN_RESUME", "1") == "0":
            shutil.rmtree(self.processed_dir)
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        items: List[Dict[str, object]] = []
        skipped = 0
        # Graph building is embarrassingly parallel. VSAGNN_WORKERS=N (default: 1) fans it
        # out over N processes; each worker gets its own solc subprocesses.
        workers = int(os.environ.get("VSAGNN_WORKERS", "1") or 1)
        if workers > 1 and len(self.records) > 8:
            import multiprocessing as mp
            torch.set_num_threads(1)
            # Workers are forked, so they inherit this dataset object; passing only the record
            # index avoids pickling the (large) dataset for every task.
            global _FORK_DATASET
            _FORK_DATASET = self
            try:
                with mp.get_context("fork").Pool(workers) as pool:
                    results = pool.map(_build_index_in_fork, range(len(self.records)), chunksize=16)
            finally:
                _FORK_DATASET = None
        else:
            results = [self._build_one(i, r) for i, r in enumerate(self.records)]
        for item in results:
            if item is None:
                skipped += 1
            else:
                items.append(item)
        self._graph_paths = [Path(item["path"]) for item in items]
        self._items = items
        if skipped:
            import logging
            logging.getLogger(__name__).warning(
                "%s/%s contracts skipped (compile failure) in %s/%s",
                skipped, len(self.records), self.dataset_name, self.split_name,
            )
        manifest = {
            "signature": signature,
            "dataset_name": self.dataset_name,
            "split_name": self.split_name,
            "graph_builder": self.graph_builder.fingerprint(),
            "record_count": len(self.records),
            "skipped_compile_failure": skipped,
        }
        self.manifest_path.write_text(_json_dumps(manifest), encoding="utf-8")
        self.index_path.write_text(_json_dumps({"items": items}), encoding="utf-8")

    def __len__(self) -> int:
        return len(self.records) if not self.cache else len(self._graph_paths)

    def subsample(self, n: int, seed: int = 0) -> None:
        """Keep a random subset of n cached graphs (proxy-budget searches). Keeps the split
        index and graph paths consistent; a no-op when n >= len(self)."""
        if not self.cache or n is None or n >= len(self._graph_paths):
            return
        import random
        idx = sorted(random.Random(seed).sample(range(len(self._graph_paths)), n))
        self._graph_paths = [self._graph_paths[i] for i in idx]
        self._items = [self._items[i] for i in idx]

    # ---- slim mode (training speed-up, Sept 2026) ----
    # A pooled graph file carries the full source text, per-node metadata and other strings
    # that training never reads; unpickling them costs more than the model's forward pass.
    # In slim mode each graph is loaded from a tensor-only copy (x, edge_index, edge_type)
    # written next to the pool on first use, and labels/masks come from the split index as
    # before. Evaluation keeps the full graphs (the text baselines need the source).
    slim: bool = False
    SLIM_KEYS = ("x", "edge_index", "edge_type")

    def _slim_path(self, idx: int) -> Path:
        p = self._graph_paths[idx]
        return p.parent.parent / "slim" / p.parent.name / p.name

    def _load_slim(self, idx: int):
        from torch_geometric.data import Data
        sp = self._slim_path(idx)
        if sp.exists():
            try:
                t = torch.load(sp, weights_only=True)
                return Data(**{k: t[k] for k in self.SLIM_KEYS})
            except Exception:
                pass
        full = torch.load(self._graph_paths[idx], weights_only=False)
        t = {k: getattr(full, k) for k in self.SLIM_KEYS}
        try:
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp = sp.with_suffix(f".{os.getpid()}.tmp")
            torch.save(t, tmp)
            tmp.replace(sp)
        except OSError:
            pass
        return Data(**t)

    def __getitem__(self, idx: int):
        if not self.cache:
            return self.graph_builder.build(self.records[idx])
        data = self._load_slim(idx) if self.slim else torch.load(self._graph_paths[idx], weights_only=False)
        item = self._items[idx] if idx < len(self._items) else None
        if item is not None:
            # The pooled graph is shared across datasets/splits and label rules: the split
            # index is the source of truth for labels, masks and split membership.
            labels = dict(item.get("labels") or {})
            mask_src = (item.get("metadata") or {}).get("label_mask") or {}
            data.y = torch.tensor([[float(labels.get(v, 0)) for v in VULNERABILITY_TYPES]], dtype=torch.float)
            data.y_mask = torch.tensor([[float(mask_src.get(v, 1)) for v in VULNERABILITY_TYPES]], dtype=torch.float)
            # Graph-level side information (optimisation stage): the compiler generation of the
            # contract as a one-hot over GENERATIONS (from the manifest's pragma_generation, else
            # from the compiler chosen at build time), and the source corpus (0 wild, 1 DIVE).
            meta = item.get("metadata") or {}
            gen = meta.get("pragma_generation") or _generation_of(getattr(data, "compiler_version", None))
            data.gen = generation_one_hot(gen)
            data.src = torch.tensor([[1.0 if str(meta.get("source") or meta.get("dataset") or "").lower() == "dive" else 0.0]], dtype=torch.float)
            if self.slim:
                return data
            # Identity also comes from the index: a pooled graph may have been built for the same
            # source under another dataset's contract id (the pool is keyed by source hash only).
            if item.get("contract_id"):
                data.contract_id = str(item["contract_id"])
            if item.get("source_hash"):
                data.source_hash = str(item["source_hash"])
            data.labels = labels
            data.split = item.get("split", "")
            data.dataset_name = self.dataset_name
            data.record_metadata = json.dumps(dict(item.get("metadata") or {}), default=str, sort_keys=True)
        return data
