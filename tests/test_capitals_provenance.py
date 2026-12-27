"""The verifier must not relabel a historical run as a newer one."""

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "6a0d4be640cef53427fad1e7ff57f5bfb50f7a94c5f1500ea0c669b4172ace54"


def test_historic_result_and_current_source_are_distinct():
    if not (ROOT / "benchmarks/verify003.py").is_file():
        pytest.skip("historical benchmark files are not shipped in the sdist")
    from benchmarks.verify003 import check_capitals_provenance

    recorded = json.loads((ROOT / "benchmarks/results/v003/capitals.json").read_text())[
        "script_sha256"
    ]
    current = hashlib.sha256((ROOT / "benchmarks/capitals003.py").read_bytes()).hexdigest()
    assert recorded == ORIGINAL and recorded != current
    check_capitals_provenance(recorded, current)
    with pytest.raises(AssertionError, match="historic"):
        check_capitals_provenance(current, current)
    with pytest.raises(AssertionError, match="unrecognized"):
        check_capitals_provenance(recorded, "0" * 64)
