"""CLI entry point for `neural-telemetry`."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from neural_telemetry import __version__
from neural_telemetry.demo_trainer import DemoMLPTrainer
from neural_telemetry.server import create_server


def _find_chromium_binary() -> str | None:
    """Find Edge or Chrome executable for frameless `--app=` second-monitor launch."""
    candidates: list[str] = []
    if sys.platform.startswith("win"):
        program_files = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        for base in program_files:
            if not base:
                continue
            candidates.extend(
                [
                    str(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                    str(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"),
                ]
            )
    else:
        for name in (
            "msedge",
            "microsoft-edge",
            "google-chrome",
            "chromium",
            "chromium-browser",
            "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "/mnt/c/Program Files/Microsoft/Edge/Application/msedge.exe",
            "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
        ):
            found = shutil.which(name) or (name if Path(name).is_file() else None)
            if found:
                candidates.append(found)

    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


def launch_app_window(url: str) -> bool:
    """Launch a frameless Edge/Chrome `--app=` window; falls back to default browser."""
    binary = _find_chromium_binary()
    if binary:
        try:
            subprocess.Popen(
                [
                    binary,
                    f"--app={url}",
                    "--window-size=1600,900",
                    "--disable-features=TranslateUI",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except OSError:
            pass
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neural-telemetry",
        description="Universal ambient second-monitor neural-network training visualizer.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in live ambient 2-class MLP training demo (default).",
    )
    source.add_argument(
        "--watch",
        metavar="PATH",
        help="Tail a schema-v1 telemetry.jsonl file read-only.",
    )
    source.add_argument(
        "--hei-research",
        action="store_true",
        help="Attach read-only to $HOME/.local/state/hei-research runs.",
    )
    parser.add_argument(
        "--fault",
        choices=sorted(DemoMLPTrainer.FAULTS),
        help="Plant a known fault in the demo and see which check notices it: "
        + "; ".join(f"{name} = {text}" for name, text in DemoMLPTrainer.FAULTS.items())
        + ".",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--hei-state-dir",
        metavar="DIR",
        help="Override hei-research state directory (optional).",
    )
    parser.add_argument(
        "--project-dir",
        metavar="DIR",
        help=(
            "Project root containing research/ registries for the read-only Project tab "
            "(optional)."
        ),
    )
    parser.add_argument(
        "--run",
        metavar="RUN_ID",
        help="Specific hei-research run ID (e.g. EXP-...) to open initially.",
    )
    parser.add_argument(
        "--run-name",
        metavar="NAME",
        help="Optional display name for the run.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8787,
        help="Localhost HTTP port (default: 8787).",
    )
    parser.add_argument(
        "--app",
        action="store_true",
        help="Open a frameless Edge/Chrome window for a second monitor.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.fault and (args.watch or args.hei_research):
        parser.error("--fault only works with --demo")
    if args.watch:
        mode = "watch"
    elif args.hei_research:
        mode = "hei"
    else:
        mode = "demo"

    try:
        server = create_server(
            host="127.0.0.1",
            port=args.port,
            mode=mode,
            watch_path=args.watch,
            hei_state_dir=args.hei_state_dir,
            hei_run_id=args.run,
            project_dir=args.project_dir,
            run_name=args.run_name,
            demo_fault=args.fault,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: could not bind 127.0.0.1:{args.port}: {exc}", file=sys.stderr)
        return 1

    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print(f"neural-telemetry [{mode.upper()}] listening at {url}  (Ctrl+C to stop)")
    if args.watch:
        print(f"  watching (read-only): {args.watch}")
    elif args.hei_research:
        print("  attached (read-only): hei-research state")

    if args.app:
        launch_app_window(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down neural-telemetry...")
    finally:
        server.hub.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
