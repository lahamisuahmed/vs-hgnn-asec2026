from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import shutil
from typing import Dict, Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..data.types import ContractRecord, VULNERABILITY_TYPES
from ..live.baselines import HeuristicBaseline


def _binary_labels(record: ContractRecord) -> Dict[str, int]:
    return {v: int(record.labels.get(v, 0)) for v in VULNERABILITY_TYPES}


def _majority_label(records: Sequence[ContractRecord]) -> Dict[str, int]:
    if not records:
        return {v: 0 for v in VULNERABILITY_TYPES}
    labels = {}
    for vuln in VULNERABILITY_TYPES:
        positives = sum(int(record.labels.get(vuln, 0)) for record in records)
        labels[vuln] = int(positives >= (len(records) / 2))
    return labels


def _positive_rate(records: Sequence[ContractRecord]) -> Dict[str, float]:
    if not records:
        return {v: 0.0 for v in VULNERABILITY_TYPES}
    return {v: sum(int(record.labels.get(v, 0)) for record in records) / len(records) for v in VULNERABILITY_TYPES}


def _stable_random_score(contract_id: str, vuln: str, *, seed: int = 0) -> float:
    token = f"{seed}:{contract_id}:{vuln}".encode("utf-8")
    value = hashlib.sha256(token).hexdigest()[:16]
    return int(value, 16) / float(16**16 - 1)


@dataclass(frozen=True)
class BaselineProfile:
    majority: Dict[str, int]
    prevalence: Dict[str, float]


def build_baseline_profile(records: Sequence[ContractRecord]) -> BaselineProfile:
    return BaselineProfile(majority=_majority_label(records), prevalence=_positive_rate(records))


def predict_heuristic(source_code: str) -> Dict[str, int]:
    return HeuristicBaseline().analyze(source_code)


def predict_majority(profile: BaselineProfile) -> Dict[str, int]:
    return dict(profile.majority)


def predict_negative() -> Dict[str, int]:
    return {v: 0 for v in VULNERABILITY_TYPES}


def predict_stable_random(contract_id: str, profile: BaselineProfile, *, seed: int = 0) -> Dict[str, int]:
    predictions: Dict[str, int] = {}
    for vuln in VULNERABILITY_TYPES:
        predictions[vuln] = int(_stable_random_score(contract_id, vuln, seed=seed) < profile.prevalence.get(vuln, 0.0))
    return predictions


def logits_from_predictions(predictions: Dict[str, int]) -> Dict[str, float]:
    return {v: (10.0 if int(flag) else -10.0) for v, flag in predictions.items()}


class PerClassSklearnBaseline:
    def __init__(self, vectorizer, classifiers: Dict[str, object], constants: Dict[str, int]):
        self.vectorizer = vectorizer
        self.classifiers = classifiers
        self.constants = constants

    def predict_logits(self, records: Sequence[ContractRecord]) -> Dict[str, list[float]]:
        if self.vectorizer is None:
            features = None
        else:
            features = self.vectorizer.transform([record.source_code for record in records])
        logits = {v: [] for v in VULNERABILITY_TYPES}
        for vuln in VULNERABILITY_TYPES:
            if vuln in self.constants:
                value = 10.0 if self.constants[vuln] else -10.0
                logits[vuln] = [value for _ in records]
                continue
            clf = self.classifiers[vuln]
            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(features)[:, 1]
                logits[vuln] = [float(np.log(max(p, 1e-6) / max(1.0 - p, 1e-6))) for p in proba]
            else:
                logits[vuln] = [float(v) for v in clf.decision_function(features)]
        return logits


def fit_tfidf_logreg_baseline(records: Sequence[ContractRecord], *, seed: int = 0) -> PerClassSklearnBaseline:
    vectorizer = TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|0x[0-9A-Fa-f]+|\d+", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform([record.source_code for record in records])
    classifiers: Dict[str, object] = {}
    constants: Dict[str, int] = {}
    for vuln in VULNERABILITY_TYPES:
        y = np.array([int(record.labels.get(vuln, 0)) for record in records])
        unique = np.unique(y)
        if len(unique) < 2:
            constants[vuln] = int(unique[0]) if len(unique) else 0
            continue
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(matrix, y)
        classifiers[vuln] = clf
    return PerClassSklearnBaseline(vectorizer, classifiers, constants)


def _summary_features(source: str) -> list[float]:
    lower = source.lower()
    return [
        float(len(source)),
        float(source.count("function ")),
        float(source.count("modifier ")),
        float(source.count("contract ")),
        float(source.count("if ")),
        float(source.count("for ")),
        float(source.count("while ")),
        float(source.count("=")),
        float(lower.count(".call")),
        float(lower.count("delegatecall")),
        float(lower.count("staticcall")),
        float(lower.count("block.timestamp")),
        float(len(re.findall(r"\b(public|external|private|internal)\b", lower))),
        float(len(re.findall(r"\b(uint|int|address|mapping)\b", lower))),
    ]


class SummaryFeatureBaseline:
    def __init__(self, classifiers: Dict[str, object], constants: Dict[str, int]):
        self.classifiers = classifiers
        self.constants = constants

    def predict_logits(self, records: Sequence[ContractRecord]) -> Dict[str, list[float]]:
        matrix = np.array([_summary_features(record.source_code) for record in records], dtype=float)
        logits = {v: [] for v in VULNERABILITY_TYPES}
        for vuln in VULNERABILITY_TYPES:
            if vuln in self.constants:
                value = 10.0 if self.constants[vuln] else -10.0
                logits[vuln] = [value for _ in records]
                continue
            clf = self.classifiers[vuln]
            proba = clf.predict_proba(matrix)[:, 1]
            logits[vuln] = [float(np.log(max(p, 1e-6) / max(1.0 - p, 1e-6))) for p in proba]
        return logits


def fit_graph_summary_logreg_baseline(records: Sequence[ContractRecord], *, seed: int = 0) -> SummaryFeatureBaseline:
    matrix = np.array([_summary_features(record.source_code) for record in records], dtype=float)
    classifiers: Dict[str, object] = {}
    constants: Dict[str, int] = {}
    for vuln in VULNERABILITY_TYPES:
        y = np.array([int(record.labels.get(vuln, 0)) for record in records])
        unique = np.unique(y)
        if len(unique) < 2:
            constants[vuln] = int(unique[0]) if len(unique) else 0
            continue
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(matrix, y)
        classifiers[vuln] = clf
    return SummaryFeatureBaseline(classifiers, constants)


def slither_baseline_status() -> dict[str, str]:
    path = shutil.which("slither")
    if not path:
        return {"status": "skipped", "reason": "Slither executable is not installed or not on PATH"}
    return {"status": "available", "path": path, "reason": "Slither integration is optional and not run by default"}


def mythril_baseline_status() -> dict[str, str]:
    path = shutil.which("myth") or shutil.which("mythril")
    if not path:
        return {"status": "skipped", "reason": "Mythril executable is not installed or not on PATH"}
    return {"status": "available", "path": path, "reason": "Mythril integration is optional and not run by default"}
