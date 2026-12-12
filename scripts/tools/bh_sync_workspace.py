"""Sync local codebase as tar.gz into BitaHub dev machine's temporary disk (/root/fabPM/workspace).

Usage:
    python scripts/tools/bh_sync_workspace.py --machine a22178826451677184905540
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bh_run import fetch_ssh_credentials, run_remote  # noqa: E402

LOCAL_ROOT = Path(r"D:\model\fabPM")

def make_code_tar() -> bytes:
    """Pack local codebase into an in-memory tar.gz, excluding bulky dirs."""
    buf = io.BytesIO()
    
    # Dirs/patterns to include or exclude
    # We want: gr00t_4090_infra, scripts, _worktrees/stage2-eval (configs & policy)
    exclude_suffixes = {".pyc", ".whl", ".zip", ".tar.gz", ".tar.zst", ".parquet", ".mp4", ".png", ".jpg"}
    exclude_dirs = {"__pycache__", ".git", ".venv_win", ".venv_linux", "win_wheels", "caches", "offline_results", "dataset_samples", "piptmp", "checkpoints", "datasets"}

    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        # 1. gr00t_4090_infra
        infra_dir = LOCAL_ROOT / "gr00t_4090_infra"
        if infra_dir.is_dir():
            for p in infra_dir.rglob("*"):
                if any(part in exclude_dirs for part in p.parts):
                    continue
                if p.suffix in exclude_suffixes:
                    continue
                rel = p.relative_to(LOCAL_ROOT)
                tar.add(p, arcname=rel.as_posix())

        # 2. scripts/
        scripts_dir = LOCAL_ROOT / "scripts"
        if scripts_dir.is_dir():
            for p in scripts_dir.rglob("*"):
                if any(part in exclude_dirs for part in p.parts):
                    continue
                if p.suffix in exclude_suffixes:
                    continue
                rel = p.relative_to(LOCAL_ROOT)
                tar.add(p, arcname=rel.as_posix())

    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="a22178826451677184905540")
    ap.add_argument("--dest", default="/root/fabPM/workspace")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    port, password = fetch_ssh_credentials(args.machine)
    print(f"[bh_sync_workspace] packing code...")
    tar_bytes = make_code_tar()
    print(f"[bh_sync_workspace] packed size: {len(tar_bytes) / 1024:.1f} KB")

    b64 = base64.b64encode(tar_bytes).decode("ascii")

    remote_script = f"""set -euo pipefail
mkdir -p '{args.dest}'
cd '{args.dest}'
echo '[remote] receiving code archive...'
printf '%s' '{b64}' | base64 -d | tar -xzf -
echo '[remote] unpacked successfully into {args.dest}:'
ls -la '{args.dest}'
"""
    return run_remote(remote_script, port, timeout=args.timeout, password=password)


if __name__ == "__main__":
    raise SystemExit(main())
