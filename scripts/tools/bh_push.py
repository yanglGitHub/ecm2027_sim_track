"""Push local files to the BitaHub instance over SSH (base64, binary-safe).

BitaHub rotates the SSH port on every start, so credentials are read live from
`bitacli devmachine get` unless --port/--password are given.

Usage:
    python scripts/tools/bh_push.py FILE [FILE ...] --dest /root/fabPM/ecm2027_sim_track
    python scripts/tools/bh_push.py robofinals/... --dest ... --strip 1

Files are addressed by their path relative to --root (default: the stage2-eval
worktree), so `--strip N` removes N leading path components.
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bh_run import fetch_ssh_credentials, run_remote  # noqa: E402

DEFAULT_ROOT = r"D:\model\fabPM\_worktrees\stage2-eval"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--dest", required=True, help="remote destination directory")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="local root used to compute relative paths")
    ap.add_argument("--strip", type=int, default=0, help="leading path components to drop")
    ap.add_argument("--machine", default="a22155182113943552971282")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    root = Path(args.root)
    port, password = args.port, args.password
    if port is None or password is None:
        auto_port, auto_pw = fetch_ssh_credentials(args.machine)
        port = port or auto_port
        password = password or auto_pw
    print(f"[bh_push] ssh port={port} dest={args.dest}")

    lines = ["set -euo pipefail", f"mkdir -p {args.dest}"]
    for spec in args.files:
        src = Path(spec)
        if not src.is_absolute():
            src = root / spec
        if not src.is_file():
            print(f"[bh_push] missing local file: {src}", file=sys.stderr)
            return 2
        try:
            rel = src.relative_to(root)
        except ValueError:
            rel = Path(src.name)
        parts = rel.parts[args.strip:] if args.strip else rel.parts
        rel_out = Path(*parts) if parts else Path(src.name)
        target = f"{args.dest.rstrip('/')}/{rel_out.as_posix()}"
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")
        parent = str(Path(target).parent).replace("\\", "/")
        lines.append(f"mkdir -p '{parent}'")
        # Decode in one shot; the payload is a single long token so CRLF can't interfere.
        lines.append(f"printf '%s' '{b64}' | base64 -d > '{target}'")
        lines.append(f"echo '[bh_push] wrote {target} ({src.stat().st_size} bytes)'")

    return run_remote("\n".join(lines) + "\n", port, args.timeout, password)


if __name__ == "__main__":
    raise SystemExit(main())
