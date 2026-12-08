"""Run Z3 SMT-LIB2 invariant proofs with bounded timeout."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent


def test_z3_invariants() -> None:
    """Every QF_LIA proof obligation in flexray.smt2 must return unsat within timeout."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    proof = PROOFS_DIR / "flexray.smt2"
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"Expected Z3 output from {proof.name}"
    assert all(line == "unsat" for line in lines), f"Unexpected Z3 output: {result.stdout}"
