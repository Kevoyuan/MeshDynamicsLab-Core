"""Fail-closed verification of the frozen v0.1-v0.5 root lock (182 files)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Union

LOCK_RELPATH = "artifacts/multilevel_solver_v06/v05_root_lock.json"
EXPECTED_LOCK_FILE_SHA256 = "52a01d92954248b161ddf10d138f94b5b5eb12daa054747bace4bfb6c46b3748"
EXPECTED_CANONICAL_DIGEST = "6ef78a3deda1669412da5064e3d21382b919b71c2eb89158a038d37d74b56262"
EXPECTED_FILE_COUNT = 182


def _canonical_digest(doc: Dict[str, Any]) -> str:
    payload = {k: v for k, v in doc.items() if k != "digest"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_v05_root_lock(repo_root: Union[str, Path] = ".", raise_on_mismatch: bool = True) -> Dict[str, Any]:
    """Verify lock file SHA-256, canonical digest, and every frozen file hash.

    Raises RuntimeError on any mismatch when raise_on_mismatch=True (fail-closed default).
    """
    root = Path(repo_root).resolve()
    lock_path = root / LOCK_RELPATH
    if not lock_path.exists():
        raise RuntimeError(f"Missing v0.5 root lock: {lock_path}")
    raw = lock_path.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    canon = _canonical_digest(doc)
    sha_map = doc.get("sha256", {})
    mismatches = []
    for rel, exp in sha_map.items():
        p = root / rel
        if not p.exists():
            mismatches.append(f"missing:{rel}")
        else:
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != exp:
                mismatches.append(f"changed:{rel}")
    report = {
        "lock_path": str(lock_path),
        "lock_file_sha256": file_sha,
        "lock_file_sha256_ok": file_sha == EXPECTED_LOCK_FILE_SHA256,
        "canonical_digest": canon,
        "canonical_digest_ok": canon == EXPECTED_CANONICAL_DIGEST,
        "frozen_file_count": len(sha_map),
        "frozen_file_count_ok": len(sha_map) == EXPECTED_FILE_COUNT,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
        "verified": (
            file_sha == EXPECTED_LOCK_FILE_SHA256
            and canon == EXPECTED_CANONICAL_DIGEST
            and len(sha_map) == EXPECTED_FILE_COUNT
            and not mismatches
        ),
    }
    if raise_on_mismatch and not report["verified"]:
        raise RuntimeError(f"v0.5 freeze violated: {report}")
    return report
