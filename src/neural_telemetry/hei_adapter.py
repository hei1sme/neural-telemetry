"""Optional read-only adapter for discovering and reading hei-research runs."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the board simply shows no backlog
    tomllib = None

HEI_STATE_ENV_VAR = "HEI_RESEARCH_STATE_DIR"
LIVE_STATES = ("queued", "running", "unknown")


@dataclass(frozen=True)
class HeiRun:
    """Metadata describing a discovered hei-research run (strictly read-only)."""

    run_id: str
    run_dir: Path
    name: str
    dataset: str
    mtime: float
    telemetry_path: Path | None = None
    result_path: Path | None = None
    log_path: Path | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "dataset": self.dataset,
            "mtime": self.mtime,
            "has_telemetry": self.telemetry_path is not None,
            "has_result": self.result_path is not None,
            "has_log": self.log_path is not None,
        }


def get_hei_state_dir(override: str | Path | None = None) -> Path:
    """Resolve the hei-research state directory without creating it."""
    if override is not None:
        return Path(override).expanduser()
    env_val = os.environ.get(HEI_STATE_ENV_VAR)
    if env_val:
        return Path(env_val).expanduser()
    return Path.home() / ".local" / "state" / "hei-research"


def _safe_read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _find_first_file(run_dir: Path, filename: str) -> Path | None:
    """Search run_dir and run_dir/artifacts (shallow) for a target file read-only."""
    candidates = [
        run_dir / filename,
        run_dir / "artifacts" / filename,
        run_dir / "output" / filename,
    ]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    artifacts = run_dir / "artifacts"
    if artifacts.is_dir():
        try:
            for child in artifacts.iterdir():
                if child.is_dir():
                    nested = child / filename
                    if nested.is_file():
                        return nested
        except OSError:
            pass
    return None


def discover_runs(
    state_dir: str | Path | None = None,
    *,
    limit: int = 25,
) -> list[HeiRun]:
    """Discover recent hei-research runs read-only. Returns [] if absent."""
    root = get_hei_state_dir(state_dir)
    runs_dir = root / "runs"
    try:
        if not runs_dir.is_dir():
            return []
        entries = list(runs_dir.iterdir())
    except OSError:
        return []

    discovered: list[HeiRun] = []
    for entry in entries:
        try:
            if not entry.is_dir():
                continue
            stat = entry.stat()
        except OSError:
            continue

        provenance = _safe_read_json(entry / "provenance.json")
        dataset = str(provenance.get("dataset") or "")
        run_name = dataset or entry.name
        telemetry_path = _find_first_file(entry, "telemetry.jsonl")
        result_path = _find_first_file(entry, "result.json")
        log_path = entry / "run.log" if (entry / "run.log").is_file() else None

        latest_mtime = stat.st_mtime
        for path in (telemetry_path, result_path, log_path):
            if path is not None:
                with contextlib.suppress(OSError):
                    latest_mtime = max(latest_mtime, path.stat().st_mtime)

        discovered.append(
            HeiRun(
                run_id=entry.name,
                run_dir=entry,
                name=run_name,
                dataset=dataset,
                mtime=latest_mtime,
                telemetry_path=telemetry_path,
                result_path=result_path,
                log_path=log_path,
                provenance=provenance,
            )
        )

    discovered.sort(key=lambda r: r.mtime, reverse=True)
    return discovered[: max(0, limit)]


def _extract_numeric(
    data: dict[str, Any],
    keys: tuple[str, ...],
) -> tuple[str | None, float | None]:
    for key in keys:
        val = data.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return key, float(val)
    return None, None


def result_json_to_events(
    result_path: Path,
    *,
    run_name: str | None = None,
) -> list[dict[str, Any]]:
    """Convert a hei-research result.json file into schema-v1 telemetry events."""
    data = _safe_read_json(result_path)
    if not data:
        return []

    # Support either a history list or a single summary dict.
    history = data.get("history") or data.get("steps") or data.get("metrics_history")
    raw_items: list[dict[str, Any]]
    if isinstance(history, list) and all(isinstance(x, dict) for x in history):
        raw_items = history
    else:
        raw_items = [data]

    is_morl = any(
        k in json.dumps(data).lower()
        for k in ("simplex", "pareto", "morl", "regret", "hypervolume")
    )
    default_mode = "morl_simplex" if is_morl else "generic"

    events: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, start=1):
        step = item.get("step", item.get("iteration", idx))
        try:
            step_int = int(step)
        except (TypeError, ValueError):
            step_int = idx

        _, loss_val = _extract_numeric(item, ("loss", "train_loss", "policy_loss"))
        metric_key, metric_val = _extract_numeric(
            item,
            ("utility", "accuracy", "acc", "reward", "return", "hypervolume", "regret", "score"),
        )
        _, grad_val = _extract_numeric(item, ("grad_norm", "grad"))
        _, lr_val = _extract_numeric(item, ("lr", "learning_rate"))

        event: dict[str, Any] = {
            "schema": 1,
            "step": step_int,
            "epoch": int(item.get("epoch", 0)) if isinstance(item.get("epoch"), int) else 0,
            "mode": str(item.get("mode") or default_mode),
            "proxy": True,
        }
        if loss_val is not None:
            event["loss"] = loss_val
        for key in ("model_graph", "meta"):
            value = item.get(key, data.get(key))
            if isinstance(value, dict):
                event[key] = value
        for key in ("layers", "activations", "weights_summary", "layer_stats", "input_features"):
            value = item.get(key)
            if isinstance(value, list):
                event[key] = value
        if any(event.get(key) for key in ("model_graph", "layers", "layer_stats")):
            event.pop("proxy")
        metrics = item.get("metrics")
        if isinstance(metrics, dict):
            event["metrics"] = {
                key: value
                for key, value in metrics.items()
                if _extract_numeric(metrics, (key,))[1] is not None
            }
        if run_name:
            event["run_name"] = run_name
        if metric_key is not None and metric_val is not None:
            event["metric_name"] = metric_key.replace("_", " ").title()
            event["metric"] = metric_val
        if grad_val is not None:
            event["grad_norm"] = grad_val
        if lr_val is not None:
            event["lr"] = lr_val
        if isinstance(item.get("plot_2d"), dict):
            event["plot_2d"] = item["plot_2d"]
        if isinstance(item.get("probs"), list):
            event["probs"] = item["probs"]
        events.append(event)

    return events


_PROGRESS_RE = re.compile(
    r"^\[(?P<tag>[^\]]+)\]\s+step=(?P<step>\d+)(?:/(?P<total>\d+))?(?P<rest>.*)$"
)
_KV_RE = re.compile(
    r"(?P<key>[A-Za-z_][\w.]*)=(?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?=\s|$)"
)


def parse_progress_line(line: str, *, run_name: str | None = None) -> dict[str, Any] | None:
    """Turn a ``[tag] step=N/T key=value ...`` run.log progress line into a metrics-only event."""
    match = _PROGRESS_RE.match(line.strip())
    if not match:
        return None
    metrics = {}
    for kv in _KV_RE.finditer(match["rest"]):
        value = float(kv["value"])
        if math.isfinite(value):
            metrics[kv["key"]] = value
    if not metrics:
        return None
    event: dict[str, Any] = {
        "schema": 1,
        "step": int(match["step"]),
        "mode": "generic",
        "proxy": True,
        "metrics": metrics,
        "run_name": run_name or match["tag"],
    }
    if match["total"]:
        event["meta"] = {"total_steps": int(match["total"])}
    if "entropy" in metrics:
        event["entropy"] = metrics["entropy"]
    return event


def merge_result_summary(events: list[dict[str, Any]], result_path: Path | None) -> None:
    """Attach a finished run's result.json metrics to its last progress sample (in place)."""
    if not events or result_path is None:
        return
    summary = result_json_to_events(result_path)
    if len(summary) != 1:
        return
    final = events[-1]
    final.setdefault("metrics", {}).update(summary[0].get("metrics", {}))


def read_log_progress(run: HeiRun) -> list[dict[str, Any]]:
    """Parse every progress line in a run.log, read-only."""
    if run.log_path is None:
        return []
    events: list[dict[str, Any]] = []
    try:
        with run.log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                event = parse_progress_line(line, run_name=run.name)
                if event is not None:
                    events.append(event)
    except OSError:
        return []
    return events


def read_run_events(run: HeiRun, *, max_events: int = 250) -> list[dict[str, Any]]:
    """Read schema-v1 events from a discovered hei-research run (strictly read-only)."""
    if run.telemetry_path is not None:
        events: list[dict[str, Any]] = []
        try:
            with run.telemetry_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        parsed.setdefault("run_name", run.name)
                        events.append(parsed)
        except OSError:
            return []
        return events[-max_events:]

    progress = read_log_progress(run)
    if progress:
        merge_result_summary(progress, run.result_path)
        return progress[-max_events:]

    if run.result_path is not None:
        return result_json_to_events(run.result_path, run_name=run.name)[-max_events:]

    return []


# ── Registry board (read-only) ────────────────────────────────────────────────


def _finite_metrics(raw: Any) -> dict[str, float]:
    try:
        data = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in data.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _backup_readonly_to_memory(path: Path) -> sqlite3.Connection:
    src = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=0.05)
    mem = sqlite3.connect(":memory:")
    try:
        src.execute("PRAGMA busy_timeout = 50")
        src.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        src.backup(mem)
    except Exception:
        mem.close()
        raise
    finally:
        src.close()
    mem.row_factory = sqlite3.Row
    return mem


def _fail_status(mode: str, error: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "verified": False,
        "fresh": False,
        "authoritative": False,
        "errors": [error] if error else [],
    }


def _resolve_snapshot_db(
    root: Path, db_name: str
) -> tuple[Path | None, dict[str, Any]]:
    """Resolve a verified Online Backup snapshot or fail cleanly without raw copies."""
    snap_dir = root / "snapshots"
    meta_path = snap_dir / "snapshot_meta.json"
    live_db = root / db_name

    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, _fail_status("verified_snapshot_invalid", str(exc))
        info = (meta.get("databases") or {}).get(db_name)
        snap_db = snap_dir / db_name
        if not info or not snap_db.is_file():
            return None, _fail_status(
                "verified_snapshot_missing", f"Missing snapshot for {db_name}"
            )
        if _sha256_file(snap_db) != info.get("sha256"):
            return None, _fail_status(
                "verified_snapshot_corrupt", f"SHA-256 mismatch for {db_name}"
            )
        ttl = float(meta.get("freshness_ttl_seconds") or 0)
        age = max(0.0, time.time() - float(meta.get("generated_at") or 0))
        fresh = age <= ttl if ttl > 0 else True
        if not fresh:
            return None, _fail_status(
                "verified_snapshot_stale", f"Snapshot stale ({age:.1f}s > {ttl:.1f}s)"
            )
        return snap_db, {
            "mode": "verified_snapshot",
            "verified": True,
            "fresh": True,
            "authoritative": True,
            "consistency_model": meta.get("consistency_model"),
            "max_skew_seconds": meta.get("max_skew_seconds"),
            "age_seconds": round(age, 2),
            "errors": [],
        }

    if not live_db.is_file():
        return None, _fail_status("absent", "")

    # Refuse reading uncoordinated live DB when active rollback journal or WAL exists.
    for sidecar in (Path(f"{live_db}-journal"), Path(f"{live_db}-wal")):
        if sidecar.exists() and sidecar.stat().st_size > 0:
            return None, _fail_status(
                "unavailable_active_writer",
                f"Active writer journal present ({sidecar.name}); verified snapshots required",
            )

    return live_db, {
        "mode": "static_readonly_backup",
        "verified": False,
        "fresh": True,
        "authoritative": False,
        "errors": [],
    }


def _snapshot_rows(
    root: Path, db_name: str, sql: str
) -> tuple[list[sqlite3.Row], dict[str, Any]]:
    """Query SQLite via verified snapshot or read-only Online Backup (no raw read_bytes)."""
    db_path, status = _resolve_snapshot_db(root, db_name)
    if db_path is None:
        return [], status
    con: sqlite3.Connection | None = None
    try:
        con = _backup_readonly_to_memory(db_path)
        check = con.execute("PRAGMA quick_check").fetchone()
        if not check or check[0] != "ok":
            return [], {
                **status,
                "verified": False,
                "authoritative": False,
                "errors": [f"PRAGMA quick_check failed for {db_name}"],
            }
        return con.execute(sql).fetchall(), status
    except (OSError, sqlite3.Error) as exc:
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            return [], {
                **status,
                "mode": "unavailable_active_writer",
                "verified": False,
                "authoritative": False,
                "errors": [str(exc)],
            }
        return [], {**status, "verified": False, "authoritative": False, "errors": [str(exc)]}
    finally:
        if con is not None:
            con.close()


def read_registry_with_status(
    state_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return hei-research registry rows and snapshot verification metadata."""
    root = get_hei_state_dir(state_dir)
    rows, status = _snapshot_rows(
        root,
        "registry.sqlite3",
        "SELECT id, name, backend, state, created, updated, detail, metrics, provenance"
        " FROM runs ORDER BY updated DESC",
    )
    if not rows and status.get("errors"):
        return [], status
    runs = []
    for row in rows:
        try:
            prov = json.loads(row["provenance"] or "{}")
        except ValueError:
            prov = {}
        prov = prov if isinstance(prov, dict) else {}
        runs.append(
            {
                "id": row["id"],
                "name": row["name"],
                "backend": row["backend"],
                "state": row["state"],
                "created": row["created"],
                "updated": row["updated"],
                "detail": row["detail"] or "",
                "metrics": _finite_metrics(row["metrics"]),
                "dataset": str(prov.get("dataset") or ""),
                "compatibility": str(prov.get("compatibility") or ""),
                "device": str(prov.get("device") or ""),
                "estimated_seconds": prov.get("estimated_seconds"),
                "max_seconds": prov.get("max_seconds"),
                "recipe": str(prov.get("recipe") or ""),
                "project_id": str(prov.get("project_id") or "legacy"),
                "experiment_card_id": prov.get("experiment_card_id"),
                "agent": prov.get("agent") if isinstance(prov.get("agent"), str) else None,
                "agent_source": (
                    prov.get("agent_source") if isinstance(prov.get("agent_source"), str) else None
                ),
            }
        )
    return runs, status


def read_registry(state_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return hei-research registry rows as plain dicts, or [] when absent/unavailable."""
    runs, _ = read_registry_with_status(state_dir)
    return runs


def run_progress(state_dir: str | Path | None, run_id: str) -> dict[str, Any] | None:
    """Latest ``step=N/T`` progress line from a run's log tail, if any."""
    log = get_hei_state_dir(state_dir) / "runs" / run_id / "run.log"
    try:
        size = log.stat().st_size
        with log.open("rb") as fh:
            fh.seek(max(0, size - 16384))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        event = parse_progress_line(line)
        if event is not None:
            total = event.get("meta", {}).get("total_steps")
            return {"step": event["step"], "total": total, "metrics": event["metrics"]}
    return None


def _local_path(recorded: str, state_root: Path) -> Path:
    path = Path(recorded)
    if path.exists():
        return path
    # shortcut: maps /home/<user>/... onto the state dir's home when served from Windows
    # (\wsl$ share or a mapped drive); assumes the default ~/.local/state/hei-research layout.
    match = re.match(r"^/home/[^/]+/(.*)$", recorded)
    root = state_root.as_posix()
    suffix = "/.local/state/hei-research"
    if match and root.endswith(suffix):
        return Path(root[: -len(suffix)]) / match[1]
    return path


def discover_backlog(
    runs: list[dict[str, Any]], state_dir: str | Path | None = None, *, limit: int = 200
) -> list[dict[str, Any]]:
    """Recipes beside ones already run whose experiment name has never been submitted."""
    if tomllib is None:
        return []
    root = get_hei_state_dir(state_dir)
    submitted = {run["name"] for run in runs}
    folders = {_local_path(run["recipe"], root).parent for run in runs if run.get("recipe")}
    backlog = []
    for folder in sorted(folders):
        try:
            recipes = sorted(folder.glob("*.toml"))
        except OSError:
            continue
        for recipe in recipes:
            try:
                if recipe.stat().st_size > 65536:
                    continue
                with recipe.open("rb") as fh:
                    experiment = tomllib.load(fh).get("experiment", {})
            except (OSError, ValueError):
                continue
            name = experiment.get("name") if isinstance(experiment, dict) else None
            if not isinstance(name, str) or name in submitted:
                continue
            backlog.append(
                {
                    "name": name,
                    "dataset": str(experiment.get("dataset") or ""),
                    "compatibility": str(experiment.get("compatibility") or ""),
                    "device": str(experiment.get("device") or ""),
                    "estimated_seconds": experiment.get("estimated_seconds"),
                    "folder": folder.name,
                }
            )
            if len(backlog) >= limit:
                return backlog
    return backlog


def read_assignments(state_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Recipe claims written by ``hei-research assign`` (experiment name -> agent), read-only."""
    path = get_hei_state_dir(state_dir) / "assignments.json"
    try:
        if path.stat().st_size > 1024 * 1024:
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        name: {k: v for k, v in entry.items() if k in ("agent", "by", "note", "assigned")}
        for name, entry in data.items()
        if isinstance(name, str) and isinstance(entry, dict) and isinstance(entry.get("agent"), str)
    }


def read_tasks_with_status(
    state_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read ``tasks.sqlite3`` via verified snapshot or idle-only backup."""
    root = get_hei_state_dir(state_dir)
    rows, status = _snapshot_rows(
        root, "tasks.sqlite3", "SELECT * FROM tasks ORDER BY priority, created"
    )
    if not rows:
        return [], status
    now = time.time()
    tasks = []
    for row in rows:
        task = dict(row)
        for key in ("depends_on", "runs", "notes"):
            try:
                value = json.loads(task.get(key) or "[]")
            except ValueError:
                value = []
            task[key] = value if isinstance(value, list) else []
        task["notes"] = task["notes"][-5:]  # the board needs the latest few, not the full log
        task["stale"] = task.get("status") == "doing" and (task.get("lease_until") or 0) < now
        tasks.append(task)
    done = {t["id"] for t in tasks if t.get("status") == "done"}
    for task in tasks:
        task["blocked_by"] = [dep for dep in task["depends_on"] if dep not in done]
    return tasks, status


def read_tasks(state_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """The agents' task board (``tasks.sqlite3`` from ``hei-research task``), read-only."""
    tasks, _ = read_tasks_with_status(state_dir)
    return tasks


def budget_summary(
    runs: list[dict[str, Any]], state_dir: str | Path | None = None
) -> dict[str, Any]:
    """7-day GPU hours per backend plus the last quota snapshot (same method as `budget`)."""
    now = time.time()
    out = {b: {"gpu_hours_7d": 0.0, "runs_7d": 0, "live": 0} for b in ("local", "kaggle", "colab")}
    for run in runs:
        slot = out.get(run["backend"])
        live = run["state"] in LIVE_STATES
        if slot is None or not (live or run["updated"] >= now - 7 * 86400):
            continue
        cuda = run.get("device") == "cuda"
        if live:
            slot["live"] += 1
            # Same cap as `hei-research budget`: a forgotten unknown run cannot grow without bound.
            cap = run.get("max_seconds")
            cap = cap if isinstance(cap, (int, float)) else 86400
            used = min(now - run["created"], cap) / 3600 if cuda else 0.0
        else:
            hours = run["metrics"].get("gpu_hours")
            wall = (run["updated"] - run["created"]) / 3600 if cuda else 0.0
            used = hours if hours is not None else wall
        slot["gpu_hours_7d"] += used
        slot["runs_7d"] += 1
    try:
        cache = get_hei_state_dir(state_dir) / "quota-cache.json"
        snapshot = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        snapshot = None
    return {"backends": out, "quota_snapshot": snapshot if isinstance(snapshot, dict) else None}


def board_snapshot(state_dir: str | Path | None = None) -> dict[str, Any]:
    """Everything the Board and System tabs need, read-only, in one payload."""
    root = get_hei_state_dir(state_dir)
    runs, reg_status = read_registry_with_status(root)
    tasks, task_status = read_tasks_with_status(root)
    claims = read_assignments(root)
    for run in runs:
        if run["state"] in LIVE_STATES:
            run["progress"] = run_progress(root, run["id"])
        if run["name"] in claims:
            run["assignee"] = claims[run["name"]]
    backlog = discover_backlog(runs, root)
    for item in backlog:
        if item["name"] in claims:
            item["assignee"] = claims[item["name"]]
    errors = [*reg_status.get("errors", []), *task_status.get("errors", [])]
    unavailable = bool(reg_status.get("errors")) or reg_status.get("mode") in {
        "unavailable_active_writer",
        "verified_snapshot_corrupt",
        "verified_snapshot_stale",
        "verified_snapshot_invalid",
        "verified_snapshot_missing",
    }
    readable = bool(runs) or reg_status.get("mode") in {
        "verified_snapshot",
        "static_readonly_backup",
    }
    return {
        "available": (not unavailable) and readable,
        "snapshot": {**reg_status, "errors": errors},
        "error": "; ".join(errors) if unavailable and errors else None,
        "runs": runs,
        "backlog": backlog,
        "tasks": tasks,
        "budget": budget_summary(runs, root),
        "generated": time.time(),
    }


def _safe_read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                rows.append(parsed)
    except (OSError, ValueError):
        return []
    return rows


def read_project_snapshot(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Read-only snapshot of a project's research/ registries (zero coupling)."""
    raw_dir = project_dir or os.environ.get("HEI_PROJECT_DIR")
    if not raw_dir:
        return {
            "available": False,
            "reason": "No project directory configured (--project-dir or HEI_PROJECT_DIR).",
        }
    root = Path(raw_dir).expanduser()
    rdir = root / "research"
    if not rdir.is_dir():
        return {
            "available": False,
            "project_dir": str(root),
            "reason": "No research/ directory found.",
        }

    state = _safe_read_json(rdir / "state.json")
    roadmap = _safe_read_json(rdir / "roadmap.json")
    claims = _safe_read_json(rdir / "claims.json").get("claims", [])
    experiments = _safe_read_json(rdir / "experiments" / "registry.json").get("experiments", [])
    papers = _safe_read_json(rdir / "literature" / "index.json").get("papers", [])
    decisions = _safe_read_jsonl(rdir / "decisions.jsonl")
    proposals = _safe_read_jsonl(rdir / "proposals.jsonl")

    phases = roadmap.get("phases", [])
    active_phase_id = roadmap.get("active_phase_id") or state.get("roadmap_phase_id")
    active_phase = next((p for p in phases if p.get("id") == active_phase_id), None)
    open_blockers = [
        b
        for b in state.get("open_blockers", [])
        if isinstance(b, dict) and b.get("status") == "open"
    ]

    return {
        "available": True,
        "project_dir": str(root),
        "project": state.get("project") or root.name,
        "project_id": state.get("project_id") or root.name,
        "publication_state": state.get("publication_state") or "unknown",
        "research_question": state.get("research_question") or "",
        "active_phase": active_phase,
        "phases": phases,
        "open_blockers": open_blockers,
        "claims": claims if isinstance(claims, list) else [],
        "experiments": experiments if isinstance(experiments, list) else [],
        "papers_count": len(papers) if isinstance(papers, list) else 0,
        "decisions": decisions[-10:],
        "pending_proposals": [p for p in proposals if p.get("status") == "pending"],
        "generated": time.time(),
    }
