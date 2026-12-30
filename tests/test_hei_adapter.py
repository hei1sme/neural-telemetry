"""Unit tests for the optional read-only hei-research adapter."""

from __future__ import annotations

import json
from pathlib import Path

from neural_telemetry.hei_adapter import (
    HEI_STATE_ENV_VAR,
    discover_runs,
    parse_progress_line,
    read_run_events,
)


def test_missing_hei_state_dir_gracefully_no_ops(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    runs = discover_runs(missing)
    assert runs == []
    # Strictly read-only: must never create the directory
    assert not missing.exists()


def test_discover_and_read_hei_runs_readonly(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"

    # Run 1: has telemetry.jsonl inside artifacts/
    r1 = runs_root / "EXP-AAA111"
    (r1 / "artifacts").mkdir(parents=True)
    (r1 / "provenance.json").write_text(
        json.dumps({"dataset": "cartpole-v1", "seed": 1}),
        encoding="utf-8",
    )
    telem = r1 / "artifacts" / "telemetry.jsonl"
    telem.write_text(
        json.dumps({"schema": 1, "step": 10, "loss": 0.42, "metric": 0.77}) + "\n",
        encoding="utf-8",
    )

    # Run 2: has result.json only (MORL simplex)
    r2 = runs_root / "EXP-BBB222"
    r2.mkdir(parents=True)
    (r2 / "provenance.json").write_text(
        json.dumps({"dataset": "simplex-toy-v0"}),
        encoding="utf-8",
    )
    res_file = r2 / "result.json"
    res_file.write_text(
        json.dumps({"step": 50, "loss": 0.18, "utility": 0.91, "regret": 0.04}),
        encoding="utf-8",
    )

    mtime_before = res_file.stat().st_mtime
    monkeypatch.setenv(HEI_STATE_ENV_VAR, str(tmp_path))

    discovered = discover_runs()
    assert len(discovered) == 2
    by_id = {r.run_id: r for r in discovered}
    assert set(by_id.keys()) == {"EXP-AAA111", "EXP-BBB222"}

    events_r1 = read_run_events(by_id["EXP-AAA111"])
    assert len(events_r1) == 1
    assert events_r1[0]["step"] == 10
    assert events_r1[0]["run_name"] == "cartpole-v1"

    events_r2 = read_run_events(by_id["EXP-BBB222"])
    assert len(events_r2) == 1
    assert events_r2[0]["mode"] == "morl_simplex"
    assert events_r2[0]["proxy"] is True
    assert events_r2[0]["metric"] == 0.91

    # Verify read-only: file untouched
    assert res_file.stat().st_mtime == mtime_before


def test_parse_progress_line_reads_run_log_format() -> None:
    line = "[toy_seed1] step=250880/4000000 sps=805 actor_upd=7840 entropy=0.9682 eps=431"
    event = parse_progress_line(line)
    assert event["step"] == 250880
    assert event["metrics"] == {"sps": 805, "actor_upd": 7840, "entropy": 0.9682, "eps": 431}
    assert event["meta"] == {"total_steps": 4000000}
    assert event["run_name"] == "toy_seed1"
    assert event["proxy"] is True
    assert parse_progress_line("  gym.logger.warn(") is None
    assert parse_progress_line("UserWarning: low.dtype=float64") is None


def test_running_job_streams_from_run_log_and_merges_final_result(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "EXP-CCC333"
    (run / "artifacts").mkdir(parents=True)
    log = run / "run.log"
    log.write_text(
        "warning noise\n"
        "[tag] step=100/200 sps=50 entropy=1.2\n"
        "[tag] step=200/200 sps=55 entropy=0.6\n",
        encoding="utf-8",
    )
    (run / "artifacts" / "result.json").write_text(
        json.dumps({"schema": 1, "metrics": {"final_entropy": 0.6, "toy_utility": 0.004}}),
        encoding="utf-8",
    )
    (found,) = discover_runs(tmp_path)
    events = read_run_events(found)
    assert [e["step"] for e in events] == [100, 200]
    assert events[-1]["metrics"]["toy_utility"] == 0.004
    assert "toy_utility" not in events[0]["metrics"]
    assert "loss" not in events[-1]
