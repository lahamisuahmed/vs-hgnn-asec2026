import functools
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional

import solcx


def extract_pragma_version(source_code: str) -> Optional[str]:
    match = re.search(r"pragma\s+solidity\s+\^?([0-9.]+)", source_code)
    return match.group(1) if match else None


def _version_tuple(version: str) -> tuple[int, int, int]:
    parts = [int(part) for part in version.split(".")[:3]]
    return tuple(parts + [0] * (3 - len(parts)))


def _match_pragma_spec(spec: str, candidates: list[str]) -> str | None:
    spec = spec.strip()
    version_match = re.fullmatch(r"([0-9]+\.[0-9]+\.[0-9]+)", spec)
    if version_match:
        exact = version_match.group(1)
        return exact if exact in candidates else None

    tokens = re.findall(r"(\^|~|>=|<=|>|<)?\s*([0-9]+\.[0-9]+\.[0-9]+)", spec)
    if not tokens:
        return None

    lower_bound = None
    upper_bound = None
    same_minor = None
    for operator, version in tokens:
        if operator in {"^", "~"}:
            lower_bound = version if lower_bound is None else lower_bound
            version_parts = version.split(".")
            same_minor = ".".join(version_parts[:2])
        elif operator in {">=", ">"}:
            if lower_bound is None or _version_tuple(version) > _version_tuple(lower_bound):
                lower_bound = version
        elif operator in {"<", "<="}:
            if upper_bound is None or _version_tuple(version) < _version_tuple(upper_bound):
                upper_bound = version
        else:
            return version

    filtered = candidates
    if lower_bound is not None:
        filtered = [candidate for candidate in filtered if _version_tuple(candidate) >= _version_tuple(lower_bound)]
    if upper_bound is not None:
        filtered = [candidate for candidate in filtered if _version_tuple(candidate) < _version_tuple(upper_bound)]
    if same_minor is not None:
        filtered = [candidate for candidate in filtered if candidate.startswith(same_minor)]
    return filtered[-1] if filtered else None


_BASE_CANDIDATES = ["0.4.22", "0.4.23", "0.4.24", "0.4.25", "0.4.26", "0.5.17", "0.6.12", "0.7.6", "0.8.19", "0.8.24"]


@functools.lru_cache(maxsize=1)
def _installed_native_versions() -> tuple[str, ...]:
    """Native solc binaries already present (``~/.solcx/solc-vX.Y.Z``); widens the candidate list."""
    root = Path(os.environ.get("SOLCX_BINARY_PATH", Path.home() / ".solcx"))
    found = []
    if root.is_dir():
        for entry in root.iterdir():
            m = re.fullmatch(r"solc-v([0-9]+\.[0-9]+\.[0-9]+)", entry.name)
            if m:
                found.append(m.group(1))
    return tuple(sorted(found, key=_version_tuple))


def choose_compiler_version(source_code: str, default: str = "0.8.19") -> str:
    """Pick the solc version for a source from its pragma.

    An exact pin (``pragma solidity 0.8.17;``) can only be compiled by that very version, so it is
    returned as is (a missing native binary falls back to the npm JS build of that version, which
    is installed on first use).  Ranges are matched against the base list plus whatever native
    versions are installed, newest match first.
    """
    pragma_match = re.search(r"pragma\s+solidity\s+([^;]+);", source_code)
    if not pragma_match:
        return default
    spec = pragma_match.group(1).strip()
    exact = re.fullmatch(r"=?\s*([0-9]+\.[0-9]+\.[0-9]+)", spec)
    if exact:
        return exact.group(1)
    candidates = sorted(set(_BASE_CANDIDATES) | set(_installed_native_versions()), key=_version_tuple)
    chosen = _match_pragma_spec(spec, candidates)
    return chosen or default


_SOLCJS_ROOT = Path(os.environ.get("VSAGNN_SOLCJS_DIR", Path.home() / ".solcjs"))
_SOLCJS_DRIVER = Path(__file__).with_name("solcjs_compile.js")


def _solcjs_package(version: str) -> Path:
    """Return the npm `solc@<version>` package dir, installing it on first use (needs node + npm)."""
    prefix = _SOLCJS_ROOT / f"v{version}"
    pkg = prefix / "node_modules" / "solc"
    if not (pkg / "package.json").exists():
        prefix.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "install", "--silent", "--no-audit", "--no-fund", "--prefix", str(prefix), f"solc@{version}"],
                       check=True, capture_output=True, timeout=600)
    return pkg


def _compile_standard_solcjs(standard_input: dict, version: str) -> dict:
    pkg = _solcjs_package(version)
    proc = subprocess.run(["node", str(_SOLCJS_DRIVER), str(pkg)], input=json.dumps(standard_input),
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise solcx.exceptions.SolcError(f"solcjs failed: {proc.stderr[:500]}", command=[], return_code=proc.returncode,
                                         stdin_data="", stdout_data="", stderr_data=proc.stderr)
    return json.loads(proc.stdout)


def _native_available(version: str) -> bool:
    try:
        solcx.set_solc_version(version)
        return True
    except (solcx.exceptions.SolcNotInstalled, OSError, PermissionError):
        return False


def compile_ast(source_code: str, version: str) -> dict:
    """Compile ``source_code`` and return the *compact* AST (``nodeType``/``nodes`` schema).

    Standard-JSON compilation is used deliberately: the legacy combined-json path
    (``compile_source(output_values=["ast"])``) returns the *legacy* AST format
    (``name``/``attributes``/``children``) for solc < 0.8, which the semantic-graph
    extractor does not understand and which silently degrades every pre-0.8
    contract to a single-node, edgeless graph.
    """
    standard_input = {
        "language": "Solidity",
        "sources": {"contract.sol": {"content": source_code}},
        "settings": {"outputSelection": {"*": {"": ["ast"]}}},
    }
    use_js = os.environ.get("VSAGNN_FORCE_SOLCJS") == "1" or not _native_available(version)
    if use_js:
        # No usable native binary for this version/CPU (e.g. ARM Linux): use the npm JS build.
        compiled = _compile_standard_solcjs(standard_input, version)
    else:
        compiled = solcx.compile_standard(standard_input, solc_version=version, allow_empty=True)
    errors = [e for e in compiled.get("errors", []) if e.get("severity") == "error"]
    if errors:
        raise solcx.exceptions.SolcError(
            "; ".join(e.get("formattedMessage", e.get("message", "")) for e in errors)[:2000],
            command=[], return_code=1, stdin_data="", stdout_data="", stderr_data="",
        )
    ast = compiled.get("sources", {}).get("contract.sol", {}).get("ast")
    if not ast or "nodeType" not in ast:
        raise solcx.exceptions.SolcError("solc returned no compact AST", command=[], return_code=0, stdin_data="", stdout_data="", stderr_data="")
    return ast
