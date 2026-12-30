"""Unit and integration tests for the localhost HTTP/SSE server and security."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from neural_telemetry.demo_trainer import DemoMLPTrainer
from neural_telemetry.logger import TelemetryLogger
from neural_telemetry.server import (
    ReadOnlyFileTailer,
    create_server,
    resolve_static_asset,
    validate_watch_path,
)


def test_refuses_non_loopback_bind() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        create_server(host="0.0.0.0", port=0, mode="demo")


def test_resolve_static_asset_blocks_path_traversal(tmp_path: Path) -> None:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<h1>ok</h1>", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    assert resolve_static_asset("/", static) == (static / "index.html").resolve()
    assert resolve_static_asset("/static/index.html", static) == (static / "index.html").resolve()
    assert resolve_static_asset("/../secret.txt", static) is None
    assert resolve_static_asset("/static/../secret.txt", static) is None
    assert resolve_static_asset("/%2e%2e/secret.txt", static) is None
    assert resolve_static_asset("/index.html\x00.txt", static) is None
    assert resolve_static_asset("/..\\secret.txt", static) is None


def test_validate_watch_path_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_watch_path("bad\x00path.jsonl")
    with pytest.raises(ValueError):
        validate_watch_path(tmp_path)  # directory, not file
    with pytest.raises(ValueError):
        validate_watch_path(tmp_path / ".." / "escape.jsonl", allowed_root=tmp_path)


def test_readonly_file_tailer_handles_appends_partials_and_truncation(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.jsonl"
    tailer = ReadOnlyFileTailer(path)
    assert tailer.poll() == []

    # Write partial line first; tailer must wait until newline
    path.write_text('{"step":1,"loss":0.5', encoding="utf-8")
    assert tailer.poll() == []

    # Complete the line + append a second line
    with path.open("a", encoding="utf-8") as fh:
        fh.write('}\n{"step":2,"loss":0.4}\n')
    events = tailer.poll()
    assert len(events) == 2
    assert events[0]["step"] == 1
    assert events[1]["step"] == 2

    # Simulate file truncation / restart (shorter content than previous offset)
    path.write_text('{"step":1,"loss":0.9}\n', encoding="utf-8")
    events2 = tailer.poll()
    assert len(events2) == 1
    assert events2[0]["loss"] == pytest.approx(0.9)


def test_http_security_and_live_sse_watch(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "live.jsonl"
    server = create_server(
        host="127.0.0.1",
        port=0,
        mode="watch",
        watch_path=jsonl_path,
        poll_interval=0.04,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Static UI & security traversal checks
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        assert resp.status == 200
        assert "neural telemetry" in body.lower()
        assert resp.getheader("X-Content-Type-Options") == "nosniff"

        conn.request("GET", "/static/../../pyproject.toml")
        resp_trav = conn.getresponse()
        resp_trav.read()
        assert resp_trav.status == 404

        conn.request("GET", "/api/status")
        resp_status = conn.getresponse()
        status_data = json.loads(resp_status.read().decode("utf-8"))
        assert resp_status.status == 200
        assert status_data["source_badge"] == "LIVE"
        conn.close()

        # 2. Live SSE stream receives events appended via TelemetryLogger
        sse_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        sse_conn.request("GET", "/events")
        sse_resp = sse_conn.getresponse()
        assert sse_resp.status == 200
        assert "text/event-stream" in (sse_resp.getheader("Content-Type") or "")

        logger = TelemetryLogger(jsonl_path, run_name="sse-test", mode="classification")
        logger.log(step=7, epoch=1, loss=0.33, metric_name="Accuracy", metric=0.88)

        received_event = None
        deadline = time.monotonic() + 3.0
        current_event_name = ""
        while time.monotonic() < deadline:
            raw_line = sse_resp.fp.readline().decode("utf-8", errors="replace").strip()
            if raw_line.startswith("event:"):
                current_event_name = raw_line.split(":", 1)[1].strip()
            elif raw_line.startswith("data:") and current_event_name == "telemetry":
                received_event = json.loads(raw_line.split(":", 1)[1].strip())
                break

        sse_conn.close()
        assert received_event is not None
        assert received_event["step"] == 7
        assert received_event["loss"] == pytest.approx(0.33)
        assert received_event["run_name"] == "sse-test"
    finally:
        server.shutdown()
        server.hub.stop()
        server.server_close()
        thread.join(timeout=2.0)


def test_demo_trainer_learns_and_emits_schema_v1() -> None:
    trainer = DemoMLPTrainer(seed=7, grid_size=12, cycle_steps=120, dataset="xor")
    first = trainer.step()
    assert first["schema"] == 1
    assert first["mode"] == "classification"
    assert first["plot_2d"]["type"] == "decision_boundary"
    assert len(first["plot_2d"]["grid_values"]) == 144
    assert "val_loss" in first
    assert "weight_norm" in first
    assert "update_ratio" in first
    assert len(first["layer_stats"]) == 4
    assert len(first["weight_hist"]) == 16
    assert set(first["confusion"].keys()) == {"tp", "fp", "tn", "fn"}
    assert first["meta"]["dataset"] == "xor"

    last = first
    for _ in range(45):
        last = trainer.step()
    assert last["step"] == 46
    assert last["loss"] < first["loss"]


def test_demo_control_endpoint_works_in_demo_and_rejects_in_watch(tmp_path: Path) -> None:
    demo_server = create_server(host="127.0.0.1", port=0, mode="demo", demo_interval=0.05)
    demo_port = demo_server.server_address[1]
    demo_thread = threading.Thread(target=demo_server.serve_forever, daemon=True)
    demo_thread.start()

    try:
        conn = http.client.HTTPConnection("127.0.0.1", demo_port, timeout=5)
        headers = {"Content-Type": "application/json"}
        body = json.dumps({"dataset": "rings", "lr": 0.06, "speed_hz": 12}).encode("utf-8")
        conn.request("POST", "/api/demo/control", body=body, headers=headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert data["ok"] is True
        assert data["dataset"] == "rings"
        assert data["lr"] == pytest.approx(0.06)

        # Invalid dataset should return 400
        bad_body = json.dumps({"dataset": "invalid_ds"}).encode("utf-8")
        conn.request("POST", "/api/demo/control", body=bad_body, headers=headers)
        bad_resp = conn.getresponse()
        bad_resp.read()
        assert bad_resp.status == 400
        conn.close()
    finally:
        demo_server.shutdown()
        demo_server.hub.stop()
        demo_server.server_close()
        demo_thread.join(timeout=2.0)

    # Watch mode must reject demo controls
    watch_server = create_server(
        host="127.0.0.1",
        port=0,
        mode="watch",
        watch_path=tmp_path / "ro.jsonl",
    )
    watch_port = watch_server.server_address[1]
    watch_thread = threading.Thread(target=watch_server.serve_forever, daemon=True)
    watch_thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", watch_port, timeout=5)
        body = json.dumps({"action": "reset"}).encode("utf-8")
        conn.request(
            "POST",
            "/api/demo/control",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
        conn.close()
    finally:
        watch_server.shutdown()
        watch_server.hub.stop()
        watch_server.server_close()
        watch_thread.join(timeout=2.0)


def _get(url: str, **headers: str) -> int:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=3) as r:
            return r.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_requests_from_other_websites_are_refused() -> None:
    server = create_server(port=0, mode="demo", demo_interval=5.0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _get(f"{base}/api/history") == 200
        assert _get(f"{base}/api/history", Host="evil.example") == 403
        assert _get(f"{base}/api/history", Host="localhost.evil.example:80") == 403
        assert _get(f"{base}/api/history", Origin="https://evil.example") == 403
        assert _get(f"{base}/api/history", Origin="null") == 403
        assert _get(f"{base}/api/history", **{"Sec-Fetch-Site": "cross-site"}) == 403
        # Following a link to the page itself is fine.
        assert _get(f"{base}/", **{"Sec-Fetch-Site": "cross-site"}) == 200
        request = urllib.request.Request(
            f"{base}/api/demo/control",
            data=b'{"action":"pause"}',
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=3)
        assert refused.value.code == 403
        assert server.hub._demo_paused is False
    finally:
        server.shutdown()
        server.hub.stop()
        server.server_close()


def test_non_finite_and_broken_lines_do_not_stop_live_updates(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text("", encoding="utf-8")
    server = create_server(port=0, mode="watch", watch_path=path, poll_interval=0.01)
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write('{"step":1,"loss":NaN,"grad_norm":1e999}\n')
            fh.write("[" * 20000 + "\n")
            fh.write('{"step":2,"loss":0.5}\n')
        deadline = time.monotonic() + 3
        while len(server.hub.history()) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.hub.history() == [
            {"step": 1, "loss": None, "grad_norm": None},
            {"step": 2, "loss": 0.5},
        ]
    finally:
        server.hub.stop()
        server.server_close()


def test_tailer_keeps_text_split_inside_a_character(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    line = '{"step":1,"run_name":"thử\u2028nghiệm"}\n'.encode()
    cut = line.index("ử".encode()) + 1
    path.write_bytes(line[:cut])
    tailer = ReadOnlyFileTailer(path)
    assert tailer.poll() == []
    with path.open("ab") as fh:
        fh.write(line[cut:])
    assert tailer.poll() == [{"step": 1, "run_name": "thử\u2028nghiệm"}]


def test_tailer_reads_only_the_end_of_a_very_large_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("neural_telemetry.server.MAX_BACKLOG_BYTES", 100)
    path = tmp_path / "t.jsonl"
    path.write_text("".join(f'{{"step":{i}}}\n' for i in range(1000)), encoding="utf-8")
    steps = [event["step"] for event in ReadOnlyFileTailer(path).poll()]
    assert 5 <= len(steps) <= 10 and steps[-1] == 999


def test_demo_fault_freezes_one_layer_after_its_start() -> None:
    trainer = DemoMLPTrainer(dataset="moons", fault="frozen", grid_size=2)
    events = [trainer.step() for _ in range(DemoMLPTrainer.FAULT_STEP + 6)]
    norms = [[row["weight_norm"] for row in ev["layer_stats"]] for ev in events]
    assert norms[90][1] != norms[99][1]
    assert norms[-1][1] == norms[-5][1]  # Hidden 1 stands still
    assert norms[-1][2] != norms[-5][2]  # Hidden 2 keeps learning
    with pytest.raises(ValueError, match="Unknown demo fault"):
        DemoMLPTrainer(fault="nope")
