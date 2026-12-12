"""Run a local bash script on the BitaHub 2x4090 dev machine over SSH (base64, no encoding issues).

Usage:
    python scripts/tools/bh_run.py <local_script.sh> [--port N] [--timeout SEC] [--stream]

Keeps stdout/stderr merged; the remote script is transferred as base64 so Chinese
paths and CRLF never get mangled by the Windows shell.
"""

from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
import time
from pathlib import Path

HOST = "xj-member.bitahub.com"
USER = "root"
# Fallback only: BitaHub rotates both port and password on every start.
# Prefer --port / --password, or let --auto fetch them from `bitacli devmachine get`.
DEFAULT_PORT = 42042
DEFAULT_PASSWORD = "4b^K@uree2T8oPk"
PY = r"D:\model\fabPM\.venv_win\Scripts\python.exe"
ASKPASS = Path(r"D:\model\fabPM\piptmp\askpass_bh.cmd")


def _bitacli_command() -> list[str]:
    """Resolve a runnable bitacli invocation.

    On Windows ``bitacli`` is a npm shim: the bare name is ``bitacli.ps1``/``.cmd``,
    which ``subprocess`` cannot exec directly (WinError 2).  Prefer the node entry
    point so the call works from any Python process.
    """
    import shutil

    npm_dir = Path(os.environ.get("APPDATA", "")) / "npm"
    node = npm_dir / "node.exe"
    entry = npm_dir / "node_modules" / "@bitahub" / "bitacli" / "dist" / "index.js"
    if node.is_file() and entry.is_file():
        return [str(node), str(entry)]
    cmd_shim = npm_dir / "bitacli.cmd"
    if cmd_shim.is_file():
        return [str(cmd_shim)]
    found = shutil.which("bitacli")
    if found:
        return [found]
    raise RuntimeError("bitacli not found (looked for npm shim and node entry point)")


def fetch_ssh_credentials(machine_id: str) -> tuple[int, str]:
    """Read the live SSH port/password for a BitaHub dev machine via bitacli."""
    import json

    out = subprocess.run(
        [*_bitacli_command(), "devmachine", "get", machine_id],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if out.returncode != 0:
        raise RuntimeError(f"bitacli failed: {out.stderr[:500]}")
    payload = json.loads(out.stdout)
    dto = payload["data"]["latestJob"]["sshDto"]
    port = int(dto["port"])
    password = dto.get("passwordPlan") or DEFAULT_PASSWORD
    if not password:
        raise RuntimeError("no password/passwordPlan in sshDto")
    return port, password


def ensure_askpass(password: str) -> Path:
    ASKPASS.parent.mkdir(parents=True, exist_ok=True)
    ASKPASS.write_text(f'@{PY} -c "print(\'{password}\')"\n', encoding="ascii")
    return ASKPASS


def run_remote(script: str, port: int, timeout: int | None = None,
               password: str = DEFAULT_PASSWORD) -> int:
    """Run a bash script remotely.

    The script is piped through **stdin** rather than embedded in the command line:
    a base64 payload for a large file (e.g. a 27 KB evaluator plus a 16 KB test)
    blows past the Windows 32767-char command-line limit (WinError 206).
    """
    ensure_askpass(password)
    env = dict(os.environ)
    env.update(
        {
            "SSH_ASKPASS": str(ASKPASS),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": "dummy:0",
        }
    )
    cmd = [
        "ssh",
        "-F", "NUL",
        "-o", "UserKnownHostsFile=NUL",
        "-o", "StrictHostKeyChecking=no",
        "-o", "PubkeyAuthentication=no",
        "-o", "ConnectTimeout=30",
        "-o", "ServerAliveInterval=30",
        "-p", str(port),
        f"{USER}@{HOST}",
        "bash -s",
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdin is not None
    try:
        # Binary write: text mode would translate LF -> CRLF on Windows and bash
        # would then parse `set -euo pipefail\r` as an invalid option name.
        proc.stdin.buffer.write(script.encode("utf-8"))
        proc.stdin.buffer.flush()
        proc.stdin.close()
    except (BrokenPipeError, OSError) as exc:
        print(f"[bh_run] stdin write failed: {exc}")
    start = time.time()
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if timeout and time.time() - start > timeout:
                proc.kill()
                print(f"\n[bh_run] TIMEOUT after {timeout}s")
                return 124
    finally:
        proc.wait()
    return proc.returncode


def main() -> int:
    # Remote output can contain any Unicode (emoji in GR00T logs); the Windows
    # console defaults to GBK and would raise UnicodeEncodeError mid-stream.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--port", type=int, default=None, help="SSH port (default: fetch via --machine)")
    ap.add_argument("--password", default=None, help="SSH password (default: fetch via --machine)")
    ap.add_argument("--machine", default="a22155182113943552971282",
                    help="BitaHub dev machine id used to auto-fetch port/password")
    ap.add_argument("--timeout", type=int, default=0)
    args = ap.parse_args()

    port, password = args.port, args.password
    if port is None or password is None:
        try:
            auto_port, auto_pw = fetch_ssh_credentials(args.machine)
            port = port or auto_port
            password = password or auto_pw
            print(f"[bh_run] auto ssh port={port}")
        except Exception as exc:  # fall back to the documented defaults
            print(f"[bh_run] auto-credentials failed ({exc}); using defaults")
            port = port or DEFAULT_PORT
            password = password or DEFAULT_PASSWORD

    script = Path(args.script).read_text(encoding="utf-8").replace("\r\n", "\n")
    return run_remote(script, port, args.timeout or None, password)


if __name__ == "__main__":
    raise SystemExit(main())
