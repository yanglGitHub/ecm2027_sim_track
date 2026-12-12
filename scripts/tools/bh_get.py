"""Fetch a remote file from the BitaHub instance to local disk (binary-safe).

Streams base64 over SSH stdout and decodes locally, avoiding any Windows
command-line length limits and any CRLF translation on the payload.

Usage:
    python scripts/tools/bh_get.py /tmp/bundle.tar.gz offline_results/x.tar.gz
"""

from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bh_run import DEFAULT_PASSWORD, HOST, USER, ensure_askpass, fetch_ssh_credentials  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("remote")
    ap.add_argument("local")
    ap.add_argument("--machine", default="a22155182113943552971282")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--password", default=None)
    args = ap.parse_args()

    port, password = args.port, args.password
    if port is None or password is None:
        auto_port, auto_pw = fetch_ssh_credentials(args.machine)
        port = port or auto_port
        password = password or auto_pw
    ensure_askpass(password)

    env = dict(os.environ)
    env.update({
        "SSH_ASKPASS": str(ensure_askpass(password)),
        "SSH_ASKPASS_REQUIRE": "force",
        "DISPLAY": "dummy:0",
    })
    cmd = [
        "ssh", "-F", "NUL",
        "-o", "UserKnownHostsFile=NUL",
        "-o", "StrictHostKeyChecking=no",
        "-o", "PubkeyAuthentication=no",
        "-o", "ConnectTimeout=30",
        "-o", "ServerAliveInterval=30",
        "-p", str(port),
        f"{USER}@{HOST}",
        f"base64 -w0 '{args.remote}'",
    ]
    print(f"[bh_get] ssh port={port} {args.remote} -> {args.local}")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    payload = proc.stdout.read()
    err = proc.stderr.read() if proc.stderr else b""
    proc.wait()
    if proc.returncode != 0:
        print(f"[bh_get] ssh failed: {err.decode('utf-8', 'replace')[:800]}", file=sys.stderr)
        return 1
    data = base64.b64decode(b"".join(payload.split()))
    out = Path(args.local)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"[bh_get] wrote {out} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
