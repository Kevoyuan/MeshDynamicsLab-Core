"""v0.7 N2/P1 source freeze: P0 witness + 308-file lock unchanged, P1 file digests recorded."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

P1_FILES = (
    "src/meshdynamics/adaptive_solver_research/kernels.py",
    "src/meshdynamics/adaptive_solver_research/p1_candidate.py",
    "src/meshdynamics/adaptive_solver_research/p1_profile.py",
    "src/meshdynamics/adaptive_solver_research/p1_screen.py",
    "src/meshdynamics/adaptive_solver_research/p1_freeze.py",
    "tests/test_adaptive_solver_research_p1.py",
    "docs/v07_n2_execution.md",
)
WITNESS = Path("artifacts/adaptive_solver_v07/root_n1_witness.json")
LOCK = Path("artifacts/adaptive_solver_v07/v06_root_lock.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v0.7 P1 source freeze")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    witness = json.loads(WITNESS.read_text())
    p0_mismatch = [rel for rel, sha in witness["source_sha256"].items() if _sha(Path(rel)) != sha]

    lock = json.loads(LOCK.read_text())
    legacy_mismatch = [rel for rel, sha in lock["sha256"].items() if _sha(Path(rel)) != sha]
    legacy_missing = [rel for rel in lock["sha256"] if not Path(rel).exists()]

    payload: Dict[str, object] = {
        "schema_version": "adaptive_solver_v07_p1_freeze_1.0.0",
        "base_commit": "f7b136a",
        "p0_witness": str(WITNESS),
        "p0_source_sha256_checked": len(witness["source_sha256"]),
        "p0_source_mismatches": p0_mismatch,
        "legacy_lock_file_count": len(lock["sha256"]),
        "legacy_lock_mismatches": legacy_mismatch,
        "legacy_lock_missing": legacy_missing,
        "p1_source_sha256": {rel: _sha(Path(rel)) for rel in P1_FILES},
        "ok": not p0_mismatch and not legacy_mismatch and not legacy_missing,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + chr(10))
    print(json.dumps({k: payload[k] for k in ("p0_source_mismatches", "legacy_lock_mismatches", "ok")}, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
