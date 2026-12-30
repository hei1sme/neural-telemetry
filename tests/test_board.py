"""Board snapshot (hei registry, read-only) and the duck-typed PyTorch graph helpers."""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

from neural_telemetry.hei_adapter import board_snapshot, read_project_snapshot
from neural_telemetry.logger import torch_layer_stats, torch_model_graph
from neural_telemetry.server import create_server

SCHEMA = """CREATE TABLE runs (
    id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, name TEXT NOT NULL,
    backend TEXT NOT NULL, state TEXT NOT NULL, reserved INTEGER NOT NULL,
    stop_requested INTEGER NOT NULL DEFAULT 0, owner TEXT, ref TEXT,
    created REAL NOT NULL, updated REAL NOT NULL, parent TEXT, detail TEXT,
    metrics TEXT, provenance TEXT NOT NULL)"""


def _make_state(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    for name in ("exp-a", "exp-b", "exp-c"):
        (recipes / f"{name}.toml").write_text(
            f'[experiment]\nname = "{name}"\ndataset = "toy"\ncompatibility = "g1"\n'
            "estimated_seconds = 60\n",
            encoding="utf-8",
        )
    (state / "runs" / "EXP-RUN").mkdir(parents=True)
    (state / "runs" / "EXP-RUN" / "run.log").write_text(
        "noise\n[exp-b] step=50/200 sps=10 entropy=0.5\n", encoding="utf-8"
    )
    con = sqlite3.connect(state / "registry.sqlite3")
    con.execute(SCHEMA)
    rows = [
        ("EXP-DONE", "exp-a", "completed", '{"gpu_hours": 0.5, "loss": 0.1, "bad": "x"}'),
        ("EXP-RUN", "exp-b", "running", None),
    ]
    for run_id, name, state_name, metrics in rows:
        prov = {"dataset": "toy", "compatibility": "g1", "recipe": str(recipes / f"{name}.toml")}
        if name == "exp-b":
            prov |= {"agent": "codex", "agent_source": "flag"}
        provenance = json.dumps(prov)
        con.execute(
            "INSERT INTO runs (id, fingerprint, name, backend, state, reserved, created, updated,"
            " metrics, provenance) VALUES (?, ?, ?, 'local', ?, 0, 1, 2, ?, ?)",
            (run_id, run_id, name, state_name, metrics, provenance),
        )
    con.commit()
    con.close()
    (state / "assignments.json").write_text(
        json.dumps({
            "exp-c": {
                "agent": "antigravity", "by": "claude-code", "note": "next seed", "assigned": 3
            },
            "junk": "not an entry",
        }),
        encoding="utf-8",
    )
    return state


def test_board_snapshot_reads_registry_backlog_and_progress(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    registry = state / "registry.sqlite3"
    before = (registry.stat().st_mtime, registry.read_bytes())

    snap = board_snapshot(state)

    assert snap["available"] is True
    by_id = {run["id"]: run for run in snap["runs"]}
    assert by_id["EXP-DONE"]["metrics"] == {"gpu_hours": 0.5, "loss": 0.1}
    assert by_id["EXP-RUN"]["progress"] == {
        "step": 50,
        "total": 200,
        "metrics": {"sps": 10, "entropy": 0.5},
    }
    assert "progress" not in by_id["EXP-DONE"]
    assert (by_id["EXP-RUN"]["agent"], by_id["EXP-RUN"]["agent_source"]) == ("codex", "flag")
    assert by_id["EXP-DONE"]["agent"] is None  # runs from before attribution stay unattributed
    if sys.version_info >= (3, 11):
        (item,) = snap["backlog"]
        assert item["name"] == "exp-c"
        assert item["assignee"] == {
            "agent": "antigravity", "by": "claude-code", "note": "next seed", "assigned": 3
        }
    assert snap["snapshot"]["mode"] == "static_readonly_backup"
    assert snap["snapshot"]["authoritative"] is False
    # Read-only: the registry file is byte-for-byte untouched.
    assert (registry.stat().st_mtime, registry.read_bytes()) == before


def test_board_snapshot_consumes_verified_and_rejects_bad_snapshots(
    tmp_path: Path,
) -> None:
    import hashlib
    import time

    state = _make_state(tmp_path)
    # 1. Active rollback journal without verified snapshots/ -> fail safely
    (state / "registry.sqlite3-journal").write_bytes(b"active-journal-bytes")
    refused = board_snapshot(state)
    assert refused["available"] is False
    assert refused["runs"] == []
    assert refused["snapshot"]["mode"] == "unavailable_active_writer"
    (state / "registry.sqlite3-journal").unlink()

    # 2. Verified Online Backup snapshot -> authoritative True
    snap_dir = state / "snapshots"
    snap_dir.mkdir()
    dbs = {}
    for name in ("registry.sqlite3", "tasks.sqlite3"):
        src = state / name
        if src.is_file():
            dst = snap_dir / name
            s_con = sqlite3.connect(src)
            d_con = sqlite3.connect(dst)
            s_con.backup(d_con)
            d_con.close()
            s_con.close()
            dbs[name] = {"sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
    (snap_dir / "snapshot_meta.json").write_text(
        json.dumps({
            "schema_version": 1,
            "generated_at": time.time(),
            "freshness_ttl_seconds": 60,
            "consistency_model": "per_db_atomic_independent",
            "max_skew_seconds": 0.01,
            "databases": dbs,
        }),
        encoding="utf-8",
    )
    ok = board_snapshot(state)
    assert ok["available"] is True
    assert ok["snapshot"]["mode"] == "verified_snapshot"
    assert ok["snapshot"]["verified"] is True
    assert ok["snapshot"]["authoritative"] is True
    assert len(ok["runs"]) == 2

    # 3. Stale snapshot -> fail safely
    (snap_dir / "snapshot_meta.json").write_text(
        json.dumps({"generated_at": 1.0, "freshness_ttl_seconds": 10, "databases": dbs}),
        encoding="utf-8",
    )
    stale = board_snapshot(state)
    assert stale["available"] is False
    assert stale["snapshot"]["mode"] == "verified_snapshot_stale"

    # 4. Corrupt snapshot -> fail safely
    (snap_dir / "snapshot_meta.json").write_text(
        json.dumps({"generated_at": time.time(), "freshness_ttl_seconds": 60, "databases": dbs}),
        encoding="utf-8",
    )
    (snap_dir / "registry.sqlite3").write_bytes(b"corrupt")
    corrupt = board_snapshot(state)
    assert corrupt["available"] is False
    assert corrupt["snapshot"]["mode"] == "verified_snapshot_corrupt"


def test_read_project_snapshot_and_http_endpoint(tmp_path: Path) -> None:
    import urllib.request

    proj = tmp_path / "proj"
    rdir = proj / "research"
    (rdir / "experiments").mkdir(parents=True)
    (rdir / "literature").mkdir(parents=True)
    (rdir / "state.json").write_text(
        json.dumps({
            "project": "Test Project",
            "publication_state": "dev",
            "research_question": "Does X work?",
            "roadmap_phase_id": "phase-1",
            "open_blockers": [{"id": "b1", "status": "open", "description": "Need seed 2"}],
        }),
        encoding="utf-8",
    )
    (rdir / "roadmap.json").write_text(
        json.dumps({
            "active_phase_id": "phase-1",
            "phases": [{"id": "phase-1", "status": "active", "title": "Eval"}],
        }),
        encoding="utf-8",
    )
    (rdir / "claims.json").write_text(
        json.dumps({"claims": [{"id": "c1", "status": "hypothesis", "title": "T"}]}),
        encoding="utf-8",
    )
    (rdir / "experiments" / "registry.json").write_text(
        json.dumps({"experiments": [{"id": "e1", "status": "planned", "title": "E"}]}),
        encoding="utf-8",
    )
    (rdir / "decisions.jsonl").write_text(
        json.dumps({"id": "dec_1", "kind": "GO", "human_id": "owner", "rationale": "ok"}) + "\n",
        encoding="utf-8",
    )

    snap = read_project_snapshot(proj)
    assert snap["available"] is True
    assert snap["project"] == "Test Project"
    assert len(snap["claims"]) == 1
    assert len(snap["decisions"]) == 1

    srv = create_server(port=0, mode="demo", project_dir=proj)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/hei/project", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["available"] is True
        assert payload["project"] == "Test Project"
    finally:
        srv.shutdown()
        srv.hub.stop()
        srv.server_close()
        thread.join(timeout=2)


def test_board_snapshot_reads_task_board_and_budget(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    con = sqlite3.connect(state / "tasks.sqlite3")
    con.execute(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL, kind TEXT NOT NULL,"
        " status TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 2, agent TEXT, lease_until REAL,"
        " created_by TEXT, created REAL NOT NULL, updated REAL NOT NULL,"
        " depends_on TEXT NOT NULL DEFAULT '[]', recipe TEXT, runs TEXT NOT NULL DEFAULT '[]',"
        " notes TEXT NOT NULL DEFAULT '[]', result TEXT)"
    )
    con.executemany(
        "INSERT INTO tasks (id, title, kind, status, priority, agent, lease_until, created,"
        " updated, depends_on, runs) VALUES (?, ?, 'experiment', ?, ?, ?, ?, 1, 2, ?, ?)",
        [
            ("T-AAAAAA", "Toy sweep", "doing", 1, "codex", 1.0, "[]", '["EXP-RUN"]'),
            ("T-BBBBBB", "Write-up", "todo", 2, None, None, '["T-AAAAAA"]', "[]"),
        ],
    )
    con.commit()
    con.close()
    (state / "quota-cache.json").write_text(
        json.dumps({"checked": 5, "kaggle": {"gpu": {"used_hours": 10, "total_hours": 30}}}),
        encoding="utf-8",
    )

    snap = board_snapshot(state)

    tasks = {task["id"]: task for task in snap["tasks"]}
    assert tasks["T-AAAAAA"]["stale"] is True  # lease ended at t=1
    assert tasks["T-AAAAAA"]["runs"] == ["EXP-RUN"]
    assert tasks["T-BBBBBB"]["blocked_by"] == ["T-AAAAAA"]
    assert snap["budget"]["backends"]["local"]["live"] == 1
    # The completed fixture run ended in 1970, outside the 7-day window.
    assert snap["budget"]["backends"]["local"]["runs_7d"] == 1
    assert snap["budget"]["quota_snapshot"]["kaggle"]["gpu"]["total_hours"] == 30


def test_board_snapshot_fails_safely_on_held_exclusive_write_lock(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    writer = sqlite3.connect(state / "registry.sqlite3")
    writer.execute("BEGIN EXCLUSIVE")  # active writer holding an exclusive lock
    try:
        snap = board_snapshot(state)
        assert snap["available"] is False
        assert snap["runs"] == []
        assert snap["snapshot"]["mode"] == "unavailable_active_writer"
    finally:
        writer.rollback()
        writer.close()


def test_board_snapshot_without_registry_is_unavailable(tmp_path: Path) -> None:
    snap = board_snapshot(tmp_path / "missing")
    assert (snap["available"], snap["runs"], snap["backlog"], snap["tasks"]) == (False, [], [], [])
    assert snap["budget"]["quota_snapshot"] is None
    assert not (tmp_path / "missing").exists()  # reading never creates the state dir


class _Tensor:
    def __init__(self, values):
        self.values = values
        self.grad = None

    def detach(self):
        return self

    def pow(self, exponent):
        return _Tensor([v**exponent for v in self.values])

    def sum(self):
        return sum(self.values)


class _Module:
    def __init__(self, params=(), **children):
        self._params = list(params)
        self._children = children

    def children(self):
        return iter(self._children.values())

    def parameters(self, recurse=True):
        return iter(self._params)

    def named_modules(self, prefix=""):
        yield prefix, self
        for name, child in self._children.items():
            yield from child.named_modules(f"{prefix}.{name}" if prefix else name)


class _Linear(_Module):
    def __init__(self, out_features, values):
        super().__init__([_Tensor(values)])
        self.out_features = out_features


def test_torch_helpers_build_graph_and_layer_stats_without_torch() -> None:
    model = _Module(encoder=_Linear(8, [3.0, 4.0]), act=_Module(), head=_Linear(2, [1.0]))
    model._children["head"]._params[0].grad = _Tensor([0.6, 0.8])

    graph = torch_model_graph(model)
    assert [n["id"] for n in graph["nodes"]] == ["encoder", "head"]  # parameter-free act skipped
    assert graph["nodes"][0] == {
        "id": "encoder", "label": "encoder", "kind": "_Linear", "shape": [None, 8]
    }
    assert graph["edges"] == [{"source": "encoder", "target": "head"}]

    stats = {row["id"]: row for row in torch_layer_stats(model)}
    assert stats["encoder"] == {"id": "encoder", "weight_norm": 5.0}
    assert stats["head"]["grad_norm"] == pytest.approx(1.0)
    assert math.isclose(stats["head"]["weight_norm"], 1.0)
