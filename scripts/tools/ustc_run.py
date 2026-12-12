#!/usr/bin/env python3
"""Run a local bash script on a remote host over SSH (base64 transfer, no quoting issues).

Mirrors scripts/tools/bh_run.py but for the USTC hosts, which use key auth and a
different endpoint. Keeps stdout/stderr merged and forces UTF-8 on Windows.

Usage:
    python scripts/tools/ustc_run.py <local_script.sh> --host vilab [--timeout SEC]
"""

from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
import time
from pathlib import Path

HOSTS = {
    "vilab": {
        "alias": "vilab_via_mac",
        "key": r"C:\Users\刘阳\.ssh\vilab_wangyc_id_rsa",
    },
    "medical": {
        "alias": None,  # no ~/.ssh/config block; explicit params
        "key": r"C:\Users\刘阳\.ssh\vilab_wangyc_id_rsa",
        "host": "100.114.214.4",
        "port": 19096,
        "user": "wangyuchen",
    },
    "a100": {
        "alias": "a100_via_mac",
        "key": None,  # password auth handled elsewhere
    },
}


def run_remote(script: str, host_key: str = "vilab", timeout: int | None = None) -> int:
    spec = HOSTS[host_key]
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote_cmd = f"echo {b64} | base64 -d | bash -s"

    if spec.get("alias"):
        cmd = [
            "ssh", "-i", spec["key"],
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=30",
            spec["alias"], remote_cmd,
        ]
    else:
        cmd = [
            "ssh", "-i", spec["key"],
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=30",
            "-p", str(spec["port"]),
            f"{spec['user']}@{spec['host']}", remote_cmd,
        ]

    env = dict(os.environ)
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    start = time.time()
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if timeout and time.time() - start > timeout:
                proc.kill()
                print(f"\n[ustc_run] TIMEOUT after {timeout}s")
                return 124
    finally:
        proc.wait()
    return proc.returncode


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--host", default="vilab", choices=sorted(HOSTS))
    ap.add_argument("--timeout", type=int, default=0)
    args = ap.parse_args()
    script = Path(args.script).read_text(encoding="utf-8").replace("\r\n", "\n")
    return run_remote(script, args.host, args.timeout or None)


if __name__ == "__main__":
    raise SystemExit(main())
