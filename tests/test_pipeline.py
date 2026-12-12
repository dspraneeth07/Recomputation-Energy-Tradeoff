"""The whole pipeline on tiny shapes with the proxy backend: no joules, no verdicts."""
import json

import pytest

pytest.importorskip("torch")


def test_smoke_session_runs_and_claims_nothing(tmp_path):
    from reversecross.analysis import analyze
    from reversecross.backends import ProxyBackend
    from reversecross.cli import load_config
    from reversecross.measurement import run_session
    from reversecross.reporting import write_outputs

    cfg = load_config("config.small.yaml")
    run_session(cfg, tmp_path, ProxyBackend())
    preds = json.loads((tmp_path / "predictions.json").read_text())
    assert preds["status"] == "UNTESTED"
    metrics = write_outputs(analyze(tmp_path, cfg), cfg, tmp_path)
    assert metrics["status"] == "SMOKE_ONLY" and metrics["verdict"] is None
    assert metrics["quantities"]["energy_joules"]["value"] is None
    assert set(metrics["hypothesis_verdicts"].values()) == {"UNTESTED"}
