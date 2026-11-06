from __future__ import annotations

from pathlib import Path

import pytest

from forge_activation_monitor.synthetic import build_fixture, build_tiny_model, synthetic_cases


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory) -> dict[str, Path]:
    return build_fixture(tmp_path_factory.mktemp("fx"), seed=0)


@pytest.fixture(scope="session")
def other_model(tmp_path_factory) -> Path:
    scan, held = synthetic_cases(0)
    return build_tiny_model(tmp_path_factory.mktemp("other") / "m", [r["input"] for r in scan + held], seed=123)


@pytest.fixture(scope="session")
def scan_run(fixture_dir, tmp_path_factory) -> Path:
    from forge_activation_monitor.pipeline import ScanConfig, run_scan

    out = tmp_path_factory.mktemp("runs") / "exp1"
    return run_scan(ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]), output=str(out),
                               positive_label="unauthorized_tool_selection", seed=7))
