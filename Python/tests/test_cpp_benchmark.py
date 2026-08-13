from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_ROOT = REPO_ROOT / "CPP_Predictor"


@pytest.mark.skipif(shutil.which("g++") is None or shutil.which("make") is None, reason="C++ toolchain unavailable")
def test_cpp_parity_and_benchmark_report() -> None:
    subprocess.run(["make", "clean", "all"], cwd=CPP_ROOT, check=True, capture_output=True, text=True)
    result = subprocess.run(
        [
            "./nba_predictor",
            "--trial-seconds",
            "0.01",
            "--trials",
            "3",
            "--warmup-iterations",
            "1000",
        ],
        cwd=CPP_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    output = result.stdout
    assert "Validation: 10/10 tests passed" in output
    assert len(re.findall(r"^Trial \d+:", output, flags=re.MULTILINE)) == 3
    durations = [float(value) for value in re.findall(r"^Trial \d+: (\d+\.\d+) s", output, flags=re.MULTILINE)]
    assert durations and min(durations) >= 0.01
    assert re.search(r"Median throughput: \d+ predictions/second", output)
    assert re.search(r"Median latency: \d+\.\d+ microseconds/prediction", output)
    assert re.search(r"Throughput min/max: \d+ / \d+ predictions/second", output)
    assert re.search(r"Throughput coefficient of variation: \d+\.\d+%", output)
    assert re.search(r"Aggregate probability checksum: [1-9]\d*\.\d+", output)
