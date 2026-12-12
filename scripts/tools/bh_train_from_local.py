"""Push local code to BitaHub instance, then launch training.

Usage:
    python scripts/tools/bh_train_from_local.py [--mode {smoke|full}] [--machine MACHINE_ID]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bh_run import fetch_ssh_credentials, run_remote  # noqa: E402
from bh_sync_workspace import make_code_tar  # noqa: E402
import base64

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--machine", default="a22178826451677184905540")
    ap.add_argument("--dest", default="/root/fabPM/workspace")
    ap.add_argument("--detach", action="store_true", help="Launch in background (nohup)")
    args = ap.parse_args()

    port, password = fetch_ssh_credentials(args.machine)
    print(f"=== 1. 打包本地代码并上传到 30GB 临时盘 ({args.dest}) ===")
    tar_bytes = make_code_tar()
    print(f"代码包大小: {len(tar_bytes) / 1024:.1f} KB")
    b64 = base64.b64encode(tar_bytes).decode("ascii")

    upload_script = f"""set -euo pipefail
mkdir -p '{args.dest}'
cd '{args.dest}'
printf '%s' '{b64}' | base64 -d | tar -xzf -
echo "=== 本地代码解压同步完成 ==="
"""
    ret = run_remote(upload_script, port, timeout=120, password=password)
    if ret != 0:
        print("代码同步失败！", file=sys.stderr)
        return ret

    print(f"=== 2. 启动训练 (mode={args.mode}) ===")
    if args.detach:
        launch_cmd = f"""set -euo pipefail
setsid nohup bash /root/fabPM/run_train.sh {args.mode} > /root/fabPM/train_launch.log 2>&1 &
sleep 2
echo "训练已在后台启动，PID: $!"
"""
    else:
        launch_cmd = f"""bash /root/fabPM/run_train.sh {args.mode}"""

    return run_remote(launch_cmd, port, timeout=7200, password=password)

if __name__ == "__main__":
    raise SystemExit(main())
