"""Localhost-only HTTP + SSE telemetry server with safe read-only file tailing."""

from __future__ import annotations

import contextlib
import json
import math
import mimetypes
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from neural_telemetry.demo_trainer import DemoMLPTrainer
from neural_telemetry.hei_adapter import (
    HeiRun,
    board_snapshot,
    discover_runs,
    get_hei_state_dir,
    merge_result_summary,
    parse_progress_line,
    read_project_snapshot,
    read_run_events,
)


def _finite_float(text: str) -> float | None:
    value = float(text)
    return value if math.isfinite(value) else None


def _parse_json_line(line: str) -> dict[str, Any] | None:
    """Parse one line. NaN, Infinity and overflowing numbers from any producer become null."""
    try:
        parsed = json.loads(line, parse_constant=lambda _: None, parse_float=_finite_float)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
MAX_HISTORY = 240
# A long run can leave a very large file; only its newest part is needed for the history.
MAX_BACKLOG_BYTES = 64 * 1024 * 1024
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; media-src blob:; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)


def _is_local_authority(authority: str) -> bool:
    """True when a ``host[:port]`` value names this computer's loopback address."""
    try:
        return urlparse(f"//{authority}").hostname in ALLOWED_HOSTS
    except ValueError:
        return False


def resolve_static_asset(request_path: str, static_root: Path = STATIC_DIR) -> Path | None:
    """Safely resolve a URL path inside static_root, blocking traversal attacks."""
    raw = unquote(request_path)
    if "\x00" in raw or "\\" in raw:
        return None
    rel = raw.lstrip("/")
    if rel == "" or rel == "index.html":
        rel = "index.html"
    elif rel.startswith("static/"):
        rel = rel[len("static/") :]
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        return None
    root = static_root.resolve()
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def validate_watch_path(watch_path: str | Path, *, allowed_root: Path | None = None) -> Path:
    """Validate a watched telemetry path (rejects null bytes, dirs, or root escapes)."""
    raw_str = str(watch_path)
    if "\x00" in raw_str:
        raise ValueError("Invalid watch path: contains null byte")
    resolved = Path(watch_path).expanduser().resolve()
    if allowed_root is not None:
        root = allowed_root.expanduser().resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Watch path escapes allowed root: {resolved}") from exc
    if resolved.exists() and resolved.is_dir():
        raise ValueError(f"Watch path is a directory, expected a JSONL file: {resolved}")
    return resolved


class ReadOnlyFileTailer:
    """Windows/WSL-safe append-only JSONL reader that never holds file locks."""

    def __init__(
        self,
        path: Path,
        parse_line: Callable[[str], dict[str, Any] | None] = _parse_json_line,
    ) -> None:
        self.path = path
        self._parse_line = parse_line
        self._offset = 0
        self._partial = b""
        self._inode: int | None = None

    def reset(self, new_path: Path | None = None) -> None:
        if new_path is not None:
            self.path = new_path
        self._offset = 0
        self._partial = b""
        self._inode = None

    def poll(self) -> list[dict[str, Any]]:
        """Read any newly appended complete JSON lines without locking the file."""
        try:
            stat = self.path.stat()
        except OSError:
            return []

        if self._inode is not None and stat.st_ino != self._inode:
            # File was replaced / rotated
            self._offset = 0
            self._partial = b""
        self._inode = stat.st_ino

        if stat.st_size < self._offset:
            # File was truncated
            self._offset = 0
            self._partial = b""

        if stat.st_size == self._offset:
            return []

        try:
            with self.path.open("rb") as fh:
                skip_partial_line = stat.st_size - self._offset > MAX_BACKLOG_BYTES
                if skip_partial_line:
                    self._offset = stat.st_size - MAX_BACKLOG_BYTES
                    self._partial = b""
                fh.seek(self._offset)
                if skip_partial_line:
                    fh.readline()
                chunk = fh.read()
                self._offset = fh.tell()
        except OSError:
            return []

        if not chunk:
            return []

        # Split bytes on newlines only: a write may end inside a multi-byte character.
        *lines, self._partial = (self._partial + chunk).split(b"\n")
        events: list[dict[str, Any]] = []
        for line in lines:
            stripped = line.decode("utf-8", errors="replace").strip()
            if not stripped:
                continue
            parsed = self._parse_line(stripped)
            if parsed is not None:
                events.append(parsed)
        return events


class TelemetryHub:
    """Thread-safe hub managing event history, SSE subscribers, and background producers."""

    def __init__(
        self,
        *,
        mode: str = "demo",
        watch_path: Path | None = None,
        hei_state_dir: Path | None = None,
        hei_run_id: str | None = None,
        project_dir: Path | None = None,
        run_name: str | None = None,
        poll_interval: float = 0.15,
        demo_interval: float = 0.12,
        demo_fault: str | None = None,
    ) -> None:
        self.mode = mode  # "demo" | "watch" | "hei"
        self.watch_path = watch_path
        self.hei_state_dir = hei_state_dir
        self.project_dir = project_dir
        self.run_name = run_name
        self.poll_interval = poll_interval
        self.demo_interval = demo_interval

        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=MAX_HISTORY)
        self._subscribers: set[queue.Queue[str]] = set()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._tailer: ReadOnlyFileTailer | None = (
            ReadOnlyFileTailer(watch_path) if watch_path is not None else None
        )
        self._demo_trainer: DemoMLPTrainer | None = (
            DemoMLPTrainer(fault=demo_fault) if self.mode == "demo" else None
        )
        self._demo_paused = False
        self._hei_runs: list[HeiRun] = []
        self._active_hei_run: HeiRun | None = None

        if self.mode == "hei":
            self.refresh_hei_runs(select_run_id=hei_run_id)

    @property
    def source_badge(self) -> str:
        if self.mode == "demo":
            return "AMBIENT"
        if self.mode == "hei":
            return "HEI-RESEARCH"
        return "LIVE"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="telemetry-hub", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            for sub in list(self._subscribers):
                with contextlib.suppress(queue.Full):
                    sub.put_nowait("")

    def subscribe(self) -> tuple[queue.Queue[str], list[dict[str, Any]]]:
        q: queue.Queue[str] = queue.Queue(maxsize=128)
        with self._lock:
            self._subscribers.add(q)
            snapshot = list(self._history)
        return q, snapshot

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event: dict[str, Any]) -> None:
        if self.run_name and "run_name" not in event:
            event = dict(event)
            event["run_name"] = self.run_name
        payload = json.dumps(event, separators=(",", ":"), allow_nan=False)
        with self._lock:
            self._history.append(event)
            dead: list[queue.Queue[str]] = []
            for sub in self._subscribers:
                try:
                    sub.put_nowait(payload)
                except queue.Full:
                    # Drop oldest frame for slow client so live stream never stalls
                    try:
                        sub.get_nowait()
                        sub.put_nowait(payload)
                    except queue.Empty:
                        pass
                    except queue.Full:
                        dead.append(sub)
            for sub in dead:
                self._subscribers.discard(sub)

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def status(self) -> dict[str, Any]:
        with self._lock:
            last = self._history[-1] if self._history else None
            clients = len(self._subscribers)
            active_run_id = self._active_hei_run.run_id if self._active_hei_run else None
        return {
            "mode": self.mode,
            "source_badge": self.source_badge,
            "run_name": (last.get("run_name") if last else None)
            or self.run_name
            or (self._active_hei_run.name if self._active_hei_run else None)
            or (self.watch_path.name if self.watch_path else "ambient-demo"),
            "watch_path": str(self.watch_path) if self.watch_path else None,
            "active_hei_run": active_run_id,
            "hei_runs_count": len(self._hei_runs),
            "views": self.optional_views(),
            "connected_clients": clients,
            "step": last.get("step", 0) if last else 0,
        }

    def optional_views(self) -> dict[str, bool]:
        """Which extra tabs have local data behind them; most installations have none."""
        registry = self.mode == "hei" or get_hei_state_dir(self.hei_state_dir).is_dir()
        project = self.project_dir is not None or bool(os.environ.get("HEI_PROJECT_DIR"))
        return {"board": registry, "system": registry, "project": project}

    def refresh_hei_runs(self, *, select_run_id: str | None = None) -> list[dict[str, Any]]:
        runs = discover_runs(self.hei_state_dir)
        with self._lock:
            self._hei_runs = runs
        if select_run_id:
            self.select_hei_run(select_run_id)
        elif self._active_hei_run is None and runs:
            # Newest run with anything readable (runs are sorted by latest file mtime,
            # so an active job writing run.log comes first).
            preferred = next(
                (r for r in runs if r.telemetry_path or r.result_path or r.log_path), runs[0]
            )
            self.select_hei_run(preferred.run_id)
        return [r.to_dict() for r in runs]

    def select_hei_run(self, run_id: str) -> bool:
        with self._lock:
            match = next((r for r in self._hei_runs if r.run_id == run_id), None)
        if match is None:
            return False
        with self._lock:
            self._active_hei_run = match
            self._history.clear()
            self._tailer = None
            if match.telemetry_path is not None:
                self._tailer = ReadOnlyFileTailer(match.telemetry_path)
        if match.telemetry_path is not None:
            return True
        if match.log_path is not None:
            # Follow run.log progress lines live; the first poll returns the backlog,
            # so nothing written between reading and tailing is lost or duplicated.
            tailer = ReadOnlyFileTailer(
                match.log_path, lambda line: parse_progress_line(line, run_name=match.name)
            )
            backlog = tailer.poll()
            if backlog:
                merge_result_summary(backlog, match.result_path)
                with self._lock:
                    self._tailer = tailer
                for ev in backlog[-MAX_HISTORY:]:
                    self.publish(ev)
                return True
        for ev in read_run_events(match):
            self.publish(ev)
        return True

    def demo_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Apply safe runtime controls to the built-in demo trainer only."""
        if self.mode != "demo" or self._demo_trainer is None:
            raise ValueError("Demo controls are only available in --demo mode")

        action = str(payload.get("action") or "").strip().lower()
        dataset = payload.get("dataset")
        lr = payload.get("lr")
        speed_hz = payload.get("speed_hz")

        if dataset is not None:
            ds = str(dataset).strip().lower()
            if ds not in DemoMLPTrainer.DATASETS:
                raise ValueError(f"Unsupported dataset: {ds}")
            self._demo_trainer.reset(dataset=ds)
            with self._lock:
                self._history.clear()

        if lr is not None:
            self._demo_trainer.set_lr(float(lr))

        if speed_hz is not None:
            hz = max(1.0, min(25.0, float(speed_hz)))
            self.demo_interval = 1.0 / hz

        if action == "reset":
            self._demo_trainer.reset()
            with self._lock:
                self._history.clear()
        elif action == "pause":
            self._demo_paused = True
        elif action == "resume":
            self._demo_paused = False
        elif action == "step":
            self._demo_paused = True
            self.publish(self._demo_trainer.step())

        return {
            "ok": True,
            "dataset": self._demo_trainer.dataset_name,
            "lr": self._demo_trainer.base_lr,
            "speed_hz": round(1.0 / max(self.demo_interval, 1e-3), 1),
            "paused": self._demo_paused,
        }

    def _run_loop(self) -> None:
        if self.mode == "demo" and self._demo_trainer is not None:
            while not self._stop_event.is_set():
                if self._demo_paused:
                    self._stop_event.wait(0.05)
                    continue
                t0 = time.monotonic()
                event = self._demo_trainer.step()
                self.publish(event)
                elapsed = time.monotonic() - t0
                wait_for = max(0.01, self.demo_interval - elapsed)
                self._stop_event.wait(wait_for)
            return

        # watch or hei mode: tail read-only
        while not self._stop_event.is_set():
            tailer = self._tailer
            if tailer is not None:
                for event in tailer.poll():
                    # One bad record must not end live updates for the rest of the run.
                    with contextlib.suppress(ValueError, TypeError, RecursionError):
                        self.publish(event)
            self._stop_event.wait(self.poll_interval)


class TelemetryHTTPServer(ThreadingHTTPServer):
    """Localhost-bound ThreadingHTTPServer holding a TelemetryHub."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        hub: TelemetryHub,
        static_dir: Path = STATIC_DIR,
    ) -> None:
        host, _port = server_address
        if host not in ALLOWED_HOSTS:
            raise ValueError(
                f"Refusing to bind to non-loopback host {host!r}; use '127.0.0.1'"
            )
        self.hub = hub
        self.static_dir = static_dir.resolve()
        super().__init__(server_address, TelemetryRequestHandler)


class TelemetryRequestHandler(BaseHTTPRequestHandler):
    """HTTP + SSE handler for static assets, API metadata, and live telemetry stream."""

    server: TelemetryHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console output clean in ambient/second-monitor mode
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    def _reject_foreign_request(self) -> bool:
        """Refuse requests that another website sends to this local server.

        Checking Host blocks DNS rebinding; checking Origin and Sec-Fetch-Site stops a page
        open in the same browser from reading telemetry or driving the demo.
        """
        origin = self.headers.get("Origin")
        cross_site = self.headers.get("Sec-Fetch-Site") == "cross-site"
        is_page = urlparse(self.path).path in ("/", "/index.html") and self.command == "GET"
        if (
            _is_local_authority(self.headers.get("Host", ""))
            and (origin is None or _is_local_authority(urlparse(origin).netloc))
            and (is_page or not cross_site)
        ):
            return False
        self._send_error_json(HTTPStatus.FORBIDDEN, "Only local requests are allowed")
        return True

    def do_POST(self) -> None:  # noqa: N802
        if self._reject_foreign_request():
            return
        parsed = urlparse(self.path)
        if parsed.path != "/api/demo/control":
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
            return
        if length <= 0 or length > 8192:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid body size")
            return
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid JSON payload")
            return
        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Expected JSON object")
            return
        try:
            result = self.server.hub.demo_control(payload)
        except (ValueError, TypeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._send_json(result)

    def do_GET(self) -> None:  # noqa: N802
        if self._reject_foreign_request():
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/status":
            self._send_json(self.server.hub.status())
            return

        if path == "/api/history":
            self._send_json({"events": self.server.hub.history()})
            return

        if path == "/api/hei/runs":
            runs = self.server.hub.refresh_hei_runs()
            self._send_json({"runs": runs})
            return

        if path == "/api/hei/board":
            # Read-only registry snapshot for the Board and System tabs (any server mode).
            self._send_json(board_snapshot(self.server.hub.hei_state_dir))
            return

        if path == "/api/hei/project":
            self._send_json(read_project_snapshot(self.server.hub.project_dir))
            return

        if path == "/api/hei/select":
            params = parse_qs(parsed.query)
            run_id = (params.get("run_id") or [""])[0]
            if not run_id or not self.server.hub.select_hei_run(run_id):
                self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown hei-research run_id")
                return
            self._send_json({"selected": run_id, "status": self.server.hub.status()})
            return

        if path == "/events":
            self._handle_sse()
            return

        asset = resolve_static_asset(path, self.server.static_dir)
        if asset is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            return

        content_type, _ = mimetypes.guess_type(str(asset))
        if not content_type:
            content_type = "application/octet-stream"
        if content_type.startswith("text/") or content_type in (
            "application/javascript",
            "text/javascript",
        ):
            content_type = f"{content_type}; charset=utf-8"

        try:
            body = asset.read_bytes()
        except OSError:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Failed to read asset")
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _handle_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        sub_queue, snapshot = self.server.hub.subscribe()
        try:
            # Send initial status metadata
            meta = json.dumps(self.server.hub.status(), separators=(",", ":"))
            self.wfile.write(f"event: status\ndata: {meta}\n\n".encode())
            # Replay buffered history so UI immediately renders sparkline + network
            for ev in snapshot:
                data = json.dumps(ev, separators=(",", ":"), allow_nan=False)
                self.wfile.write(f"event: telemetry\ndata: {data}\n\n".encode())
            self.wfile.flush()

            while not self.server.hub._stop_event.is_set():
                try:
                    payload = sub_queue.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if payload == "":
                    break
                self.wfile.write(f"event: telemetry\ndata: {payload}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.server.hub.unsubscribe(sub_queue)


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    mode: str = "demo",
    watch_path: str | Path | None = None,
    hei_state_dir: str | Path | None = None,
    hei_run_id: str | None = None,
    project_dir: str | Path | None = None,
    run_name: str | None = None,
    poll_interval: float = 0.15,
    demo_interval: float = 0.12,
    demo_fault: str | None = None,
) -> TelemetryHTTPServer:
    """Create a configured localhost-only TelemetryHTTPServer and start its hub."""
    validated_watch = validate_watch_path(watch_path) if watch_path is not None else None
    state_path = Path(hei_state_dir).expanduser() if hei_state_dir is not None else None
    proj_path = Path(project_dir).expanduser() if project_dir is not None else None
    hub = TelemetryHub(
        mode=mode,
        watch_path=validated_watch,
        hei_state_dir=state_path,
        hei_run_id=hei_run_id,
        project_dir=proj_path,
        run_name=run_name,
        poll_interval=poll_interval,
        demo_interval=demo_interval,
        demo_fault=demo_fault,
    )
    server = TelemetryHTTPServer((host, port), hub)
    hub.start()
    return server
