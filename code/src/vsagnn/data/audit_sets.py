"""Audit-derived test sets (October 2026): FORGE and DAppSCAN as manifests in the thesis schema.

Both sets label contracts from professional audit reports rather than from analysis tools, which makes them the test
population the thesis has lacked: human-found vulnerabilities at a scale beyond SmartBugs-Curated. They are used as
test sets only, exactly like Curated and DIVE (Section 3.7.4 protocol): the frozen model is scored with its wild
thresholds, then with per-source thresholds tuned on one half of the set and scored on the other.

FORGE (Chen et al., ICSE 2026; github.com/shenyimings/FORGE-Artifacts). One JSON per audit report with ``project_info``
(chain, address, compiler version, project folders) and ``findings`` (title, description, severity, hierarchical CWE
codes). Findings are reported per project, not per file, so only single-file projects are used (4,492 of 6,579;
verified sources published flat). A project is positive for a class when at least one finding maps to it under
``forge_classes``; negative otherwise (the convention of the FORGE and DAppSCAN tool benchmarks: audited, nothing of
that kind reported).

DAppSCAN (Zheng et al., TSE 2023; github.com/InPlusLab/DAppSCAN). 21,457 Solidity files from 682 audited DApp projects;
``SWCsource/<audit>/<project>/<path>.json`` lists the SWC weaknesses of a file (948 files carry at least one). Labels are
per file and map to the eight classes through SWC identifiers. The files import each other and public libraries, so each
is flattened with its project-local imports and with OpenZeppelin resolved from a node_modules directory chosen by the
file's pragma generation; files whose imports cannot be resolved are skipped and counted.

Both builders remove contracts whose exact or identifier-normalised template hash occurs in the training corpus (the
``known_hashes.json`` export of ``vsagnn.data.dive``), so that the sets are never-seen in the sense of Section 3.2.4, and
keep one representative per exact and per template hash within each set (BSC token clones are common in FORGE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .dive import _template_hash
from .types import VULNERABILITY_TYPES

# ----------------------------------------------------------------------------------------------------------------------
# FORGE: findings -> classes
# ----------------------------------------------------------------------------------------------------------------------
# A finding is assigned to a class when its CWE codes contain the class's specific CWE or its TITLE matches the class
# pattern. Titles only: descriptions mention "random", "timestamp" or "gas" in passing far too often. Access control has
# no CWE alternative because FORGE's CWE-284 subtree is dominated by owner-privilege and centralisation findings, which
# are design risks rather than missing authorisation checks; those are excluded by pattern.
FORGE_CWES: Dict[str, Set[str]] = {
    "reentrancy": {"CWE-1265"}, "arithmetic": {"CWE-190", "CWE-191"}, "unchecked_call": {"CWE-252"}, "timestamp": set(),
    "access_control": set(), "front_running": {"CWE-362"}, "denial_of_service": {"CWE-834", "CWE-835"},
    "bad_randomness": {"CWE-330", "CWE-338"},
}
FORGE_TITLE: Dict[str, str] = {
    "reentrancy": r"re-?entran",
    "arithmetic": r"(?<!gas )(?<!gas-)\b(integer |arithmetic |potential |possible )?(overflow|underflow)s?\b",
    "unchecked_call": r"unchecked (return|transfer|call|send|low-level|external)|return value(s)? (of|is|are|not|unchecked|ignored)|succeeded transfer check|unused return value|low[- ]level call",
    "timestamp": r"block\.?timestamp|block timestamp|timestamp (dependenc|manipulation|usage|reliance|is|may|can)|block values as a proxy|time manipulation|use of (block\.)?timestamp|\bnow\b (is|as|may)",
    "access_control": r"unprotected|missing (access control|authori[sz]ation|authentication|onlyowner|owner check|modifier|permission)|lack of (access control|authori[sz]ation|permission)|(incorrect|improper|broken|weak|insufficient|no) access control|anyone can|can be called by anyone|callable by (anyone|any address)|tx\.origin|unrestricted (function|access|call|minting|burn)|initiali[sz]\w* (can|may|could) be (re-?)?called|public (initiali[sz]e|mint|burn)|arbitrary (send|call|address can)|suicid|selfdestruct",
    "front_running": r"front-?run|sandwich|transaction[- ]order(ing)? (dependenc|attack)|race condition|\btod\b|\bmev\b",
    "denial_of_service": r"out[- ]of[- ]gas|gas limit|block gas|unbounded (loop|array|iteration)|denial[- ]of[- ]service|\bdos\b|infinite loop|gas griefing|loop.*(revert|fail)|unchecked array length",
    "bad_randomness": r"\brandom(ness)?\b|\bprng\b|pseudo-?random|blockhash|prevrandao|weak (source of )?entropy",
}
FORGE_EXCLUDE: Dict[str, str] = {
    "access_control": r"centrali[sz]|owner privilege|privileged owner|renounce|admin/owner|excessive authority|abusive owner|active smart contract owner|\bfee|\btax|max (transaction|wallet|tx)|limit",
    "bad_randomness": r"uninitiali[sz]ed|zero division|unreachable",
    "denial_of_service": r"optimi[sz]ation|costly|redundant|efficien",
}


def forge_classes(finding: dict) -> Set[str]:
    """The thesis classes a FORGE finding maps to (possibly none)."""
    cat = finding.get("category", {}) or {}
    cwes: Set[str] = set()
    for codes in cat.values():
        cwes.update(codes or [])
    title = (finding.get("title") or "").lower()
    out: Set[str] = set()
    for vt in VULNERABILITY_TYPES:
        by_cwe = bool(cwes & FORGE_CWES[vt])
        hit = by_cwe or bool(re.search(FORGE_TITLE[vt], title))
        if hit and not by_cwe and vt in FORGE_EXCLUDE and re.search(FORGE_EXCLUDE[vt], title):
            hit = False
        if hit:
            out.add(vt)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# DAppSCAN: SWC -> classes
# ----------------------------------------------------------------------------------------------------------------------
DAPPSCAN_SWC: Dict[str, Set[str]] = {
    "reentrancy": {"SWC-107"},
    "arithmetic": {"SWC-101"},
    "unchecked_call": {"SWC-104"},
    "timestamp": {"SWC-116"},
    # DASP access control: unprotected withdrawal / selfdestruct, default visibility, tx.origin, untrusted delegatecall,
    # arbitrary storage write
    "access_control": {"SWC-105", "SWC-106", "SWC-100", "SWC-108", "SWC-115", "SWC-112", "SWC-124"},
    "front_running": {"SWC-114"},
    "denial_of_service": {"SWC-128", "SWC-113", "SWC-126"},
    "bad_randomness": {"SWC-120"},
}


def dappscan_classes(swc_ids: Iterable[str]) -> Set[str]:
    ids = {"-".join(s.split("-")[:2]) for s in swc_ids}
    return {vt for vt, swcs in DAPPSCAN_SWC.items() if ids & swcs}


# ----------------------------------------------------------------------------------------------------------------------
# Flattening (DAppSCAN)
# ----------------------------------------------------------------------------------------------------------------------
IMPORT_RE = re.compile(r'^\s*import\s+(?:[^"\';]*?\bfrom\s+)?["\']([^"\']+)["\']\s*(?:as\s+\w+\s*)?;', re.M)
PRAGMA_RE = re.compile(r"^\s*pragma\s+solidity\s*([^;]+);", re.M)
SPDX_RE = re.compile(r"^\s*//\s*SPDX-License-Identifier:.*$", re.M)
PACKAGE_PREFIXES = ("@openzeppelin/", "openzeppelin-solidity/", "@uniswap/", "@chainlink/", "@aave/", "@balancer-labs/",
                    "@gnosis.pm/", "@ensdomains/", "hardhat/", "forge-std/", "ds-test/", "solmate/", "@rari-capital/",
                    "@sushiswap/", "@pancakeswap/", "erc721a/", "@yield-protocol/", "@boringcrypto/", "@1inch/")


# the solc version used when a file's pragma cannot be matched by vsagnn.data.parser.choose_compiler_version
GENERATION_DEFAULT = {(0, 4): "0.4.26", (0, 5): "0.5.17", (0, 6): "0.6.12", (0, 7): "0.7.6", (0, 8): "0.8.19"}


def pragma_generation(source: str) -> Optional[Tuple[int, int]]:
    m = PRAGMA_RE.search(source)
    if not m:
        return None
    mm = re.search(r"(\d+)\.(\d+)", m.group(1))
    return (int(mm.group(1)), int(mm.group(2))) if mm else None


class Flattener:
    """Resolve a Solidity file's imports into one source text, in dependency order.

    ``node_modules`` maps a pragma generation key ("0.4", "0.5", "0.6", "0.7", "0.8") to a list of node_modules
    directories searched for package imports; the entry file's generation decides which list is searched first, the
    others afterwards (an OpenZeppelin path that moved between releases is then found in a neighbouring release).
    """

    def __init__(self, node_modules: Optional[Dict[str, List[Path]]] = None):
        self.node_modules = node_modules or {}
        self.all_dirs: List[Path] = []
        for dirs in self.node_modules.values():
            for d in dirs:
                if d not in self.all_dirs:
                    self.all_dirs.append(d)

    @staticmethod
    def _package_suffix(spec: str) -> Optional[str]:
        """The part of an import that names a package path, with vendoring prefixes removed: "../node_modules/x/y.sol",
        "deps/@openzeppelin/..." and "openzeppelin-solidity-2.3.0/..." all become package paths; None for plain files."""
        s = spec
        s = re.sub(r"^(\./|\.\./)+", "", s)
        s = re.sub(r"^(node_modules|deps|lib|libs|vendor)/", "", s)
        s = re.sub(r"^(openzeppelin-solidity|zeppelin-solidity)-[0-9.]+/", r"\1/", s)
        s = re.sub(r"^@openzeppelinV[23]/", "@openzeppelin/", s)
        s = re.sub(r"^OpenZeppelin/openzeppelin-contracts(-upgradeable)?@[0-9.]+/", lambda m: "@openzeppelin/contracts" + (m.group(1) or "") + "/", s)
        s = re.sub(r"^OpenZeppelin/", "@openzeppelin/", s)
        if s.startswith(PACKAGE_PREFIXES) or s.startswith("zeppelin-solidity/") or (s.startswith("@") and "/" in s):
            return s
        return None

    def _resolve(self, spec: str, importer: Path, project_root: Path, nm_dirs: List[Path]) -> Optional[Path]:
        spec = spec.strip()
        if spec.startswith("./") or spec.startswith("../"):
            cand = (importer.parent / spec).resolve()
            return cand if cand.exists() else None
        pkg_spec = self._package_suffix(spec)
        if pkg_spec is not None:
            for nm in nm_dirs + [d for d in self.all_dirs if d not in nm_dirs]:
                cand = nm / pkg_spec
                if cand.exists():
                    return cand
            # a copy vendored inside the project (node_modules checked in, or lib/ folder)
            for base in (project_root / "node_modules", project_root / "lib", project_root / "deps", project_root):
                cand = base / pkg_spec
                if cand.exists():
                    return cand
            # the import may still be a real relative path (e.g. "../node_modules/x" present in the checkout)
            cand = (importer.parent / spec).resolve()
            return cand if cand.exists() else None
        # absolute-in-project import ("contracts/x.sol", "src/x.sol", "interfaces/x.sol")
        for base in [project_root] + [p for p in importer.parents if project_root in p.parents or p == project_root]:
            cand = base / spec
            if cand.exists():
                return cand
        cand = importer.parent / spec
        return cand if cand.exists() else None

    def flatten(self, entry: Path, project_root: Path) -> Tuple[Optional[str], dict]:
        entry = entry.resolve(); project_root = project_root.resolve()
        src0 = entry.read_text(encoding="utf-8", errors="replace")
        gen = pragma_generation(src0)
        key = f"{gen[0]}.{gen[1]}" if gen else "0.8"
        nm_dirs = self.node_modules.get(key, [])
        order: List[Path] = []
        texts: Dict[Path, str] = {}
        unresolved: List[str] = []
        visiting: Set[Path] = set()

        def visit(p: Path) -> None:
            if p in texts or p in visiting:
                return
            visiting.add(p)
            text = p.read_text(encoding="utf-8", errors="replace") if p != entry else src0
            for m in IMPORT_RE.finditer(text):
                dep = self._resolve(m.group(1), p, project_root, nm_dirs)
                if dep is None:
                    unresolved.append(m.group(1))
                else:
                    visit(dep)
            texts[p] = text
            order.append(p)
            visiting.discard(p)

        visit(entry)
        info = {"n_sources": len(order), "unresolved": sorted(set(unresolved)), "generation": key}
        if unresolved:
            return None, info
        if len(order) == 1:
            return src0, info
        parts = []
        pragma_line = PRAGMA_RE.search(src0)
        header = ["// SPDX-License-Identifier: MIT"]
        if pragma_line:
            header.append(f"pragma solidity {pragma_line.group(1).strip()};")
        # keep one experimental / abicoder pragma if any source has it
        extra = set()
        for p in order:
            for m in re.finditer(r"^\s*pragma\s+(experimental\s+ABIEncoderV2|abicoder\s+v2)\s*;", texts[p], re.M):
                extra.add(m.group(1))
        for e in sorted(extra):
            header.append(f"pragma {e};")
        parts.append("\n".join(header))
        for p in order:
            body = IMPORT_RE.sub("", texts[p])
            body = PRAGMA_RE.sub("", body)
            body = SPDX_RE.sub("", body)
            body = re.sub(r"^\s*pragma\s+(experimental\s+ABIEncoderV2|abicoder\s+v2)\s*;", "", body, flags=re.M)
            try:
                rel = p.relative_to(project_root)
            except ValueError:
                rel = p.name
            parts.append(f"\n// ---- {rel} ----\n{body.strip()}\n")
        return "\n".join(parts), info


# ----------------------------------------------------------------------------------------------------------------------
# Manifest builders
# ----------------------------------------------------------------------------------------------------------------------
def _load_known(known_hashes_file: Optional[Path]) -> Tuple[Set[str], Set[str]]:
    if known_hashes_file is None or not Path(known_hashes_file).exists():
        return set(), set()
    payload = json.loads(Path(known_hashes_file).read_text(encoding="utf-8"))
    return set(payload["exact"]), set(payload["template"])


def _record(contract_id: str, source: str, labels: Dict[str, int], dataset: str, compiler_version: str, metadata: dict) -> dict:
    return {
        "contract_id": contract_id,
        "source_code": source,
        "source_hash": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "compiler_version": compiler_version,
        "labels": labels,
        "label_mask": {vt: 1 for vt in VULNERABILITY_TYPES},
        "vulnerability_type": next((vt for vt in VULNERABILITY_TYPES if labels.get(vt)), "clean"),
        "dataset": dataset,
        "chain": metadata.pop("chain", "ethereum"),
        **metadata,
    }


def build_forge(forge_root: Path, out: Path, known_hashes_file: Optional[Path] = None, max_lines: int = 20000) -> dict:
    """FORGE single-file projects -> manifest.jsonl. Returns the build summary."""
    forge_root = Path(forge_root)
    known_exact, known_templates = _load_known(known_hashes_file)
    stats: Counter = Counter()
    per_class: Counter = Counter()
    versions: Counter = Counter()
    chains: Counter = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes: Set[str] = set(); seen_templates: Set[str] = set()
    with out.open("w", encoding="utf-8") as fh:
        for res in sorted((forge_root / "dataset" / "results").glob("*.json")):
            d = json.loads(res.read_text(encoding="utf-8", errors="replace"))
            stats["reports"] += 1
            pi = d.get("project_info", {}) or {}
            paths = pi.get("project_path", {}) or {}
            findings = d.get("findings", []) or []
            classes: Set[str] = set()
            mapped_titles: Dict[str, List[str]] = defaultdict(list)
            for fi in findings:
                for vt in forge_classes(fi):
                    classes.add(vt); mapped_titles[vt].append(fi.get("title") or "")
            for name, rel in paths.items():
                stats["projects"] += 1
                pdir = forge_root / "dataset" / rel
                sols = sorted(pdir.rglob("*.sol")) if pdir.exists() else []
                if len(sols) != 1:
                    stats["multi_file_or_missing"] += 1
                    continue
                stats["single_file"] += 1
                src = sols[0].read_text(encoding="utf-8", errors="replace")
                if not src.strip() or len(src.splitlines()) > max_lines:
                    stats["empty_or_too_long"] += 1
                    continue
                h = hashlib.sha256(src.encode("utf-8")).hexdigest()
                if h in known_exact:
                    stats["overlap_exact_with_wild"] += 1; continue
                if _template_hash(src) in known_templates:
                    stats["overlap_template_with_wild"] += 1; continue
                if h in seen_hashes:
                    stats["duplicate_within_forge"] += 1; continue
                t = _template_hash(src)
                if t in seen_templates:
                    stats["template_duplicate_within_forge"] += 1; continue
                seen_hashes.add(h); seen_templates.add(t)
                gen = pragma_generation(src)
                cv = (pi.get("compiler_version") or [None])[0] or (f"{gen[0]}.{gen[1]}" if gen else "0.8.19")
                cv = re.sub(r"^v", "", str(cv)).split("+")[0]
                labels = {vt: int(vt in classes) for vt in VULNERABILITY_TYPES}
                for vt in classes:
                    per_class[vt] += 1
                versions[f"{gen[0]}.{gen[1]}" if gen else "none"] += 1
                chains[pi.get("chain") or "n/a"] += 1
                meta = {"chain": pi.get("chain") or "ethereum", "address": pi.get("address"), "report": res.stem,
                        "project": name, "source_path": str(sols[0].relative_to(forge_root)),
                        "n_findings": len(findings), "mapped_findings": {k: v for k, v in mapped_titles.items()},
                        "severities": sorted({(fi.get("severity") or "").lower() for fi in findings if fi.get("severity")}),
                        "lines": len(src.splitlines())}
                fh.write(json.dumps(_record(f"forge_{stats['single_file']:05d}", src, labels, "forge", cv, meta)) + "\n")
                stats["records"] += 1
    summary = {"stats": dict(stats), "positives_per_class": dict(per_class), "pragma_generation": dict(versions), "chains": dict(chains)}
    out.with_name("build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_dappscan(dappscan_root: Path, out: Path, node_modules: Dict[str, List[Path]], known_hashes_file: Optional[Path] = None,
                   max_negatives: Optional[int] = 4000, seed: int = 42, max_lines: int = 20000) -> dict:
    """DAppSCAN-source files -> flattened manifest.jsonl. All files with a mapped finding are kept; negatives (files with
    no finding at all in an audited project) are sampled to ``max_negatives`` with a fixed seed, stratified by project."""
    root = Path(dappscan_root)
    src_root = root / "DAppSCAN-source" / "contracts"
    swc_root = root / "DAppSCAN-source" / "SWCsource"
    known_exact, known_templates = _load_known(known_hashes_file)
    labels_by_file: Dict[str, Set[str]] = {}
    swc_by_file: Dict[str, List[str]] = {}
    for j in swc_root.rglob("*.json"):
        d = json.loads(j.read_text(encoding="utf-8", errors="replace"))
        fp = d["filePath"]
        ids = ["-".join(s["category"].split("-")[:2]) for s in d.get("SWCs", [])]
        swc_by_file[fp] = ids
        labels_by_file[fp] = dappscan_classes(ids)
    all_files = sorted(src_root.rglob("*.sol"))
    rel_of = {p: str(p.relative_to(root)) for p in all_files}
    positives = [p for p in all_files if labels_by_file.get(rel_of[p])]
    other_finding = [p for p in all_files if rel_of[p] in labels_by_file and not labels_by_file[rel_of[p]]]
    negatives = [p for p in all_files if rel_of[p] not in labels_by_file]
    rng = random.Random(seed)
    if max_negatives is not None and len(negatives) > max_negatives:
        by_project: Dict[str, List[Path]] = defaultdict(list)
        for p in negatives:
            by_project["/".join(rel_of[p].split("/")[2:4])].append(p)
        quota = max(1, max_negatives // max(1, len(by_project)))
        sampled: List[Path] = []
        for proj, files in sorted(by_project.items()):
            rng.shuffle(files); sampled.extend(files[:quota])
        rest = [p for p in negatives if p not in set(sampled)]
        rng.shuffle(rest)
        sampled.extend(rest[: max(0, max_negatives - len(sampled))])
        negatives = sorted(sampled)
    chosen = positives + other_finding + negatives
    flattener = Flattener(node_modules)
    stats: Counter = Counter(); per_class: Counter = Counter(); versions: Counter = Counter(); unresolved: Counter = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes: Set[str] = set(); seen_templates: Set[str] = set()
    with out.open("w", encoding="utf-8") as fh:
        for i, p in enumerate(chosen):
            rel = rel_of[p]
            parts = rel.split("/")
            # DAppSCAN-source/contracts/<audit-project>/<repo>/...
            project_root = root / "/".join(parts[:4]) if len(parts) > 4 else p.parent
            stats["selected"] += 1
            flat, info = flattener.flatten(p, project_root)
            if flat is None:
                stats["unresolved_imports"] += 1
                for u in info["unresolved"]:
                    unresolved[u.split("/")[0] if u.startswith("@") else u.split("/")[0]] += 1
                continue
            if len(flat.splitlines()) > max_lines:
                stats["too_long"] += 1; continue
            h = hashlib.sha256(flat.encode("utf-8")).hexdigest()
            if h in known_exact:
                stats["overlap_exact_with_wild"] += 1; continue
            if _template_hash(flat) in known_templates:
                stats["overlap_template_with_wild"] += 1; continue
            if h in seen_hashes:
                stats["duplicate_within_dappscan"] += 1; continue
            t = _template_hash(flat)
            if t in seen_templates:
                stats["template_duplicate_within_dappscan"] += 1; continue
            seen_hashes.add(h); seen_templates.add(t)
            classes = labels_by_file.get(rel, set())
            labels = {vt: int(vt in classes) for vt in VULNERABILITY_TYPES}
            for vt in classes:
                per_class[vt] += 1
            gen = pragma_generation(flat)
            versions[f"{gen[0]}.{gen[1]}" if gen else "none"] += 1
            meta = {"chain": "ethereum", "audit": parts[2] if len(parts) > 2 else "", "project": parts[3] if len(parts) > 3 else "",
                    "source_path": rel, "swc_ids": swc_by_file.get(rel, []), "n_sources": info["n_sources"],
                    "flattened": info["n_sources"] > 1, "lines": len(flat.splitlines()),
                    "role": "positive" if classes else ("other_finding" if rel in labels_by_file else "negative")}
            fh.write(json.dumps(_record(f"dappscan_{i:05d}", flat, labels, "dappscan", GENERATION_DEFAULT.get(gen, "0.8.19"), meta)) + "\n")
            stats["records"] += 1
    summary = {"stats": dict(stats), "candidates": {"positives": len(positives), "other_finding": len(other_finding), "negatives_sampled": len(negatives),
               "all_files": len(all_files)}, "positives_per_class": dict(per_class), "pragma_generation": dict(versions),
               "unresolved_import_roots": dict(unresolved.most_common(20))}
    out.with_name("build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def default_node_modules(base: Path) -> Dict[str, List[Path]]:
    """The layout written by scripts/run_audit_sets_mac.sh: <base>/<name>/node_modules, one npm install each:
    ozl04 zeppelin-solidity 1.12.0; ozl1 openzeppelin-solidity 1.12.0; ozl openzeppelin-solidity 2.3.0; ozl2 2.0.0; oz05
    @openzeppelin/contracts 2.5.1; oz06 3.4.2 (+ oz06u upgradeable); oz32 3.2.0; oz07 3.3.0; oz08 4.9.6 (+ oz08u
    upgradeable); oz08old 4.4.2 (+ upgradeable); oz40 4.0.0; ozep contracts-ethereum-package 3.0.0 and upgrades 2.8.0;
    uni Uniswap v2/v3 core, periphery and lib; link @chainlink/contracts 0.4.2; solmate 6.2.0."""
    nm = lambda name: base / name / "node_modules"
    common = [nm("uni"), nm("link"), nm("solmate"), nm("ozep")]
    return {
        "0.4": [nm("ozl04"), nm("ozl1"), nm("ozl"), nm("ozl2"), nm("oz05")] + common,
        "0.5": [nm("oz05"), nm("ozl"), nm("ozl2"), nm("ozl04")] + common,
        "0.6": [nm("oz06"), nm("oz06u"), nm("oz32"), nm("oz07")] + common,
        "0.7": [nm("oz07"), nm("oz06"), nm("oz06u"), nm("oz32")] + common,
        "0.8": [nm("oz08"), nm("oz08u"), nm("oz08old"), nm("oz40")] + common,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the FORGE and DAppSCAN manifests (audit-derived test sets)")
    ap.add_argument("--forge", help="FORGE-Artifacts checkout")
    ap.add_argument("--dappscan", help="DAppSCAN checkout (DAppSCAN-source/contracts and SWCsource present)")
    ap.add_argument("--node-modules", help="base directory of the OpenZeppelin installs (default_node_modules layout)")
    ap.add_argument("--known-hashes", default="data/raw/wild/known_hashes.json")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--max-negatives", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    kh = Path(a.known_hashes) if a.known_hashes else None
    if a.forge:
        s = build_forge(Path(a.forge), Path(a.out_dir) / "forge" / "manifest.jsonl", kh)
        print("forge", json.dumps(s, indent=1))
    if a.dappscan:
        nm = default_node_modules(Path(a.node_modules)) if a.node_modules else {}
        s = build_dappscan(Path(a.dappscan), Path(a.out_dir) / "dappscan" / "manifest.jsonl", nm, kh, a.max_negatives, a.seed)
        print("dappscan", json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
