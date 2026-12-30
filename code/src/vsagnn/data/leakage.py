"""Near-duplicate leakage audit for benchmark train/test splits.

Detects near-duplicate contamination between a training pool and an evaluation
pool using two complementary, solc-free signals:

* MinHash / Jaccard over comment- and whitespace-normalised token shingles
  (content-level copy-paste near-duplicates).
* A Weisfeiler-Lehman graph hash over an *identifier-normalised* token graph
  (template-level clones, e.g. SolidiFI's bug-injection which reuses the same
  code skeleton with suffix-mangled identifiers such as ``_re_ent7``).

The full VS-GNN semantic graph is intentionally NOT used here: it requires
compiling each contract with its original solc version, and the 2017-era
SolidiFI corpus targets solc 0.4.x-0.7.x which cannot be provisioned in an
offline / rate-limited environment. The identifier-normalised token graph below
is derived directly from source and is, if anything, more sensitive to template
cloning because it collapses SolidiFI's renamed identifiers onto a shared label.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash

from .types import ContractRecord

# Reserved so template normalisation preserves language structure while collapsing
# user identifiers. Anything not a keyword / builtin becomes the ``ID`` token.
SOLIDITY_KEYWORDS: Set[str] = {
    "pragma", "solidity", "contract", "library", "interface", "function", "modifier",
    "constructor", "returns", "return", "public", "private", "external", "internal",
    "pure", "view", "payable", "constant", "memory", "storage", "calldata", "mapping",
    "struct", "enum", "event", "emit", "if", "else", "for", "while", "do", "break",
    "continue", "require", "assert", "revert", "throw", "new", "delete", "using", "is",
    "import", "as", "address", "bool", "string", "bytes", "byte", "uint", "int",
    "uint256", "uint8", "int256", "fixed", "ufixed", "true", "false", "wei", "gwei",
    "ether", "seconds", "minutes", "hours", "days", "weeks", "now", "this", "super",
    "msg", "block", "tx", "gasleft", "keccak256", "sha3", "sha256", "ripemd160",
    "ecrecover", "selfdestruct", "suicide", "send", "transfer", "call", "callcode",
    "delegatecall", "staticcall", "value", "gas", "sender", "origin", "timestamp",
    "number", "difficulty", "coinbase", "gaslimit", "data", "sig", "balance", "length",
    "push", "pop", "abi", "assembly", "let", "var", "anonymous", "indexed", "virtual",
    "override", "abstract", "fallback", "receive", "unchecked", "try", "catch",
}

_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|0x[0-9a-fA-F]+|\d+\.?\d*|[^\s\w]")
_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_PRAGMA_IMPORT_RE = re.compile(r"^\s*(pragma|import)\b[^\n]*$", re.MULTILINE)

_MINHASH_PERMUTATIONS = 128
_MINHASH_PRIME = (1 << 61) - 1
_MINHASH_SEED = 42
_SHINGLE_K = 5

# Near-duplicate decision threshold on exact content Jaccard.
DEFAULT_JACCARD_THRESHOLD = 0.80


def normalize_source(source: str) -> str:
    """Strip comments, pragma/import lines and case; collapse whitespace."""
    text = _COMMENT_BLOCK_RE.sub(" ", source)
    text = _COMMENT_LINE_RE.sub(" ", text)
    text = _PRAGMA_IMPORT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(source: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_source(source))


def _template_token(token: str) -> str:
    if token in SOLIDITY_KEYWORDS:
        return token
    first = token[0]
    if first.isdigit() or token.startswith("0x"):
        return "NUM"
    if first.isalpha() or first == "_":
        return "ID"
    return token


def template_tokens(source: str) -> List[str]:
    """Identifier-normalised token stream: user names -> ID, numbers -> NUM."""
    return [_template_token(t) for t in tokenize(source)]


def shingles(tokens: Sequence[str], k: int = _SHINGLE_K) -> Set[Tuple[str, ...]]:
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard(a: Set, b: Set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def _shingle_hash(shingle: Tuple[str, ...]) -> int:
    digest = hashlib.sha1("\x00".join(shingle).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class MinHasher:
    """Reproducible MinHash using universal hashing over a fixed permutation set."""

    def __init__(self, num_perm: int = _MINHASH_PERMUTATIONS, seed: int = _MINHASH_SEED):
        rng = random.Random(seed)
        self.num_perm = num_perm
        self._a = [rng.randrange(1, _MINHASH_PRIME) for _ in range(num_perm)]
        self._b = [rng.randrange(0, _MINHASH_PRIME) for _ in range(num_perm)]

    def signature(self, shingle_set: Set[Tuple[str, ...]]) -> Tuple[int, ...]:
        if not shingle_set:
            return tuple([_MINHASH_PRIME] * self.num_perm)
        bases = [_shingle_hash(s) for s in shingle_set]
        sig = []
        for a, b in zip(self._a, self._b):
            sig.append(min((a * h + b) % _MINHASH_PRIME for h in bases))
        return tuple(sig)

    @staticmethod
    def estimate(sig_a: Tuple[int, ...], sig_b: Tuple[int, ...]) -> float:
        if not sig_a or not sig_b:
            return 0.0
        matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
        return matches / len(sig_a)


def wl_structural_hash(source: str, iterations: int = 3) -> str:
    """WL graph hash over the identifier-normalised token adjacency path graph.

    Two contracts instantiated from the same template (identifiers renamed)
    produce the same normalised token stream and therefore the same hash.
    """
    tokens = template_tokens(source)
    graph = nx.DiGraph()
    if not tokens:
        graph.add_node(0, label="EMPTY")
        return weisfeiler_lehman_graph_hash(graph, node_attr="label", iterations=iterations)
    for i, tok in enumerate(tokens):
        graph.add_node(i, label=tok)
        if i > 0:
            graph.add_edge(i - 1, i)
    return weisfeiler_lehman_graph_hash(graph, node_attr="label", iterations=iterations)


@dataclass
class RecordFingerprint:
    contract_id: str
    source_hash: str
    content_shingles: Set[Tuple[str, ...]]
    template_shingles: Set[Tuple[str, ...]]
    content_signature: Tuple[int, ...]
    template_hash: str
    wl_hash: str


@dataclass
class DuplicateMatch:
    contract_id: str
    source_hash: str
    max_content_jaccard: float
    max_content_jaccard_minhash: float
    max_template_jaccard: float
    nearest_train_id: Optional[str]
    exact_source_dup: bool
    exact_template_dup: bool
    wl_structural_dup: bool
    is_near_duplicate: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class AuditResult:
    train_size: int
    eval_size: int
    jaccard_threshold: float
    matches: List[DuplicateMatch]
    minhash_num_perm: int = _MINHASH_PERMUTATIONS

    @property
    def near_duplicate_ids(self) -> List[str]:
        return [m.contract_id for m in self.matches if m.is_near_duplicate]

    def summary(self) -> Dict[str, object]:
        n = len(self.matches)
        near = self.near_duplicate_ids
        content = sorted(m.max_content_jaccard for m in self.matches)
        exact_src = sum(1 for m in self.matches if m.exact_source_dup)
        exact_tmpl = sum(1 for m in self.matches if m.exact_template_dup)
        wl = sum(1 for m in self.matches if m.wl_structural_dup)

        def pct(p: float) -> float:
            if not content:
                return 0.0
            return round(content[min(len(content) - 1, int(p * len(content)))], 4)

        return {
            "train_size": self.train_size,
            "eval_size": self.eval_size,
            "jaccard_threshold": self.jaccard_threshold,
            "minhash_num_perm": self.minhash_num_perm,
            "near_duplicate_count": len(near),
            "near_duplicate_fraction": round(len(near) / n, 4) if n else 0.0,
            "exact_source_duplicate_count": exact_src,
            "exact_template_duplicate_count": exact_tmpl,
            "wl_structural_duplicate_count": wl,
            "content_jaccard_percentiles": {
                "min": round(content[0], 4) if content else 0.0,
                "p25": pct(0.25),
                "median": pct(0.50),
                "p75": pct(0.75),
                "max": round(content[-1], 4) if content else 0.0,
            },
            "near_duplicate_at_threshold": {
                str(t): sum(1 for m in self.matches if m.max_content_jaccard >= t)
                for t in (0.7, 0.8, 0.9, 0.95, 1.0)
            },
        }


def fingerprint_record(record: ContractRecord, hasher: MinHasher) -> RecordFingerprint:
    source = record.source_code
    content = shingles(tokenize(source))
    template = shingles(template_tokens(source))
    src_hash = record.source_hash or hashlib.sha256(source.encode("utf-8")).hexdigest()
    template_hash = hashlib.sha256(
        " ".join(template_tokens(source)).encode("utf-8")
    ).hexdigest()
    return RecordFingerprint(
        contract_id=record.contract_id,
        source_hash=src_hash,
        content_shingles=content,
        template_shingles=template,
        content_signature=hasher.signature(content),
        template_hash=template_hash,
        wl_hash=wl_structural_hash(source),
    )


def audit_near_duplicates(
    train: Sequence[ContractRecord],
    evaluation: Sequence[ContractRecord],
    *,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    hasher: Optional[MinHasher] = None,
) -> AuditResult:
    """Compare an evaluation pool against a training pool for near-duplicates."""
    hasher = hasher or MinHasher()
    train_fps = [fingerprint_record(r, hasher) for r in train]
    train_source_hashes = {fp.source_hash for fp in train_fps}
    train_template_hashes = {fp.template_hash for fp in train_fps}
    train_wl_hashes = {fp.wl_hash for fp in train_fps}

    matches: List[DuplicateMatch] = []
    for rec in evaluation:
        fp = fingerprint_record(rec, hasher)
        best_j = 0.0
        best_id: Optional[str] = None
        best_est = 0.0
        best_tmpl = 0.0
        for tfp in train_fps:
            j = jaccard(fp.content_shingles, tfp.content_shingles)
            if j > best_j:
                best_j = j
                best_id = tfp.contract_id
                best_est = MinHasher.estimate(fp.content_signature, tfp.content_signature)
            tj = jaccard(fp.template_shingles, tfp.template_shingles)
            if tj > best_tmpl:
                best_tmpl = tj

        exact_source_dup = fp.source_hash in train_source_hashes
        exact_template_dup = fp.template_hash in train_template_hashes
        wl_dup = fp.wl_hash in train_wl_hashes

        reasons: List[str] = []
        if exact_source_dup:
            reasons.append("exact_source_hash_match")
        if exact_template_dup:
            reasons.append("exact_template_match")
        if wl_dup:
            reasons.append("wl_structural_match")
        if best_j >= jaccard_threshold:
            reasons.append(f"content_jaccard>={jaccard_threshold}")

        matches.append(
            DuplicateMatch(
                contract_id=fp.contract_id,
                source_hash=fp.source_hash,
                max_content_jaccard=round(best_j, 4),
                max_content_jaccard_minhash=round(best_est, 4),
                max_template_jaccard=round(best_tmpl, 4),
                nearest_train_id=best_id,
                exact_source_dup=exact_source_dup,
                exact_template_dup=exact_template_dup,
                wl_structural_dup=wl_dup,
                is_near_duplicate=bool(reasons),
                reasons=reasons,
            )
        )

    return AuditResult(
        train_size=len(train),
        eval_size=len(evaluation),
        jaccard_threshold=jaccard_threshold,
        matches=matches,
    )


def strict_filter(
    train: Sequence[ContractRecord],
    evaluation: Sequence[ContractRecord],
    audit: AuditResult,
) -> Tuple[List[ContractRecord], List[Dict[str, object]]]:
    """Return the evaluation records surviving the strict split, plus removals."""
    removed_ids = {m.contract_id: m for m in audit.matches if m.is_near_duplicate}
    kept: List[ContractRecord] = []
    removed: List[Dict[str, object]] = []
    for rec in evaluation:
        match = removed_ids.get(rec.contract_id)
        if match is None:
            kept.append(rec)
        else:
            removed.append(
                {
                    "contract_id": match.contract_id,
                    "reasons": match.reasons,
                    "nearest_train_id": match.nearest_train_id,
                    "max_content_jaccard": match.max_content_jaccard,
                    "max_template_jaccard": match.max_template_jaccard,
                }
            )
    return kept, removed
