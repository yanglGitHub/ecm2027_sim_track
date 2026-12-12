"""Sync already-compressed LeRobot v3.0 batches (batch2, batch4) from BitaHub via parallel SSH tar streams."""

import argparse
import base64
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

REMOTE_ROOT = "/训练数据/ecm2027_sim_data/Roco_ChamberTask_LeRobot_v30"
DEFAULT_LOCAL_ROOT = Path(r"D:\model\fabPM\datasets\lerobot_v30\Roco_ChamberTask_LeRobot_v30")
STAGING_ROOT = Path(r"D:\model\fabPM\datasets\lerobot_v30\.sync_staging")

REQUIRED_FILES = [
    "data/chunk-000/file-000.parquet",
    "meta/episodes/chunk-000/file-000.parquet",
    "meta/info.json",
    "meta/stats.json",
    "meta/tasks.parquet",
    "videos/observation.images.first_person_camera_rgb/chunk-000/file-000.mp4",
    "videos/observation.images.left_hand_camera_rgb/chunk-000/file-000.mp4",
    "videos/observation.images.right_hand_camera_rgb/chunk-000/file-000.mp4",
]


def is_ep_complete(ep_dir: Path) -> bool:
    if not ep_dir.is_dir():
        return False
    for rel in REQUIRED_FILES:
        fp = ep_dir / rel
        if not fp.is_file() or fp.stat().st_size <= 0:
            return False
    return True


def make_ssh_env(password: str, askpass_path: Path) -> dict[str, str]:
    askpass_path.parent.mkdir(parents=True, exist_ok=True)
    if any(c in password for c in "^&|<>()%!\""):
        py = sys.executable
        askpass_path.write_text(f'@{py} -c "print({password!r})"\n', encoding="ascii")
    else:
        askpass_path.write_text(f"@echo off\necho {password}\n", encoding="ascii")
    env = os.environ.copy()
    env["SSH_ASKPASS"] = str(askpass_path)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "dummy:0"
    return env


def ssh_base_cmd(host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-F", "NUL",
        "-o", "UserKnownHostsFile=NUL",
        "-o", "StrictHostKeyChecking=no",
        "-o", "PubkeyAuthentication=no",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-p", str(port),
        f"root@{host}",
    ]


def list_remote_ready(host: str, port: int, env: dict[str, str], batches: list[str]) -> dict[str, list[str]]:
    py_code = "\n".join([
        "import json, os",
        f"root = {REMOTE_ROOT!r}",
        f"batches = {batches!r}",
        f"req = {REQUIRED_FILES!r}",
        "out = {}",
        "for b in batches:",
        "    bd = os.path.join(root, b)",
        "    eps = []",
        "    if os.path.isdir(bd):",
        "        for d in sorted(os.listdir(bd)):",
        "            p = os.path.join(bd, d)",
        "            if d.startswith('ChamberServiceTask_') and os.path.isdir(p) and os.path.exists(os.path.join(p, '.done_crf23')):",
        "                if all(os.path.isfile(os.path.join(p, r)) and os.path.getsize(os.path.join(p, r)) > 0 for r in req):",
        "                    eps.append(d)",
        "    out[b] = eps",
        "print(json.dumps(out))",
    ])
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    cmd = ssh_base_cmd(host, port) + [f"echo {b64} | base64 -d | /opt/conda/bin/python -"]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Remote list failed ({res.returncode}): {res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def sync_one_scp(
    batch: str,
    ep: str,
    host: str,
    port: int,
    env: dict[str, str],
    local_root: Path,
    worker_id: int,
    timeout_s: int = 180,
) -> tuple[int, int, list[str]]:
    stage_dir = STAGING_ROOT / f"w{worker_id}_{batch}_{ep}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    remote_src = f"root@{host}:{REMOTE_ROOT}/{batch}/{ep}"
    cmd = [
        "scp",
        "-r",
        "-F", "NUL",
        "-o", "UserKnownHostsFile=NUL",
        "-o", "StrictHostKeyChecking=no",
        "-o", "PubkeyAuthentication=no",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-P", str(port),
        remote_src,
        str(stage_dir),
    ]
    res = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
    if res.returncode != 0:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise RuntimeError(f"scp rc={res.returncode}: {res.stderr.strip()[-200:]}")

    src = stage_dir / ep
    if not is_ep_complete(src):
        shutil.rmtree(stage_dir, ignore_errors=True)
        return 0, 0, [f"{batch}/{ep} incomplete after scp"]

    nbytes = sum(f.stat().st_size for f in src.rglob("*") if f.is_file())
    batch_dst = local_root / batch
    batch_dst.mkdir(parents=True, exist_ok=True)
    dst = batch_dst / ep
    tmp_dst = batch_dst / f".tmp_{ep}"
    shutil.rmtree(tmp_dst, ignore_errors=True)
    shutil.move(str(src), str(tmp_dst))
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(tmp_dst, dst)
    shutil.rmtree(stage_dir, ignore_errors=True)
    return 1, nbytes, []


def sync_chunk_with_retry(
    batch: str,
    eps: list[str],
    host: str,
    port: int,
    env: dict[str, str],
    local_root: Path,
    worker_id: int,
    retries: int = 3,
) -> tuple[int, int, list[str]]:
    tot_ok = 0
    tot_bytes = 0
    errs: list[str] = []
    for ep in eps:
        for attempt in range(1, retries + 1):
            try:
                ok, nb, e = sync_one_scp(batch, ep, host, port, env, local_root, worker_id)
                tot_ok += ok
                tot_bytes += nb
                errs.extend(e)
                break
            except Exception as exc:
                if attempt == retries:
                    errs.append(f"{batch}/{ep}: {exc}")
                else:
                    print(f"RETRY {attempt}/{retries} [{batch}/{ep}]: {exc}", flush=True)
                    time.sleep(2 * attempt)
    return tot_ok, tot_bytes, errs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="xj-member.bitahub.com")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--batches", nargs="+", default=["batch2", "batch4"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--local-root", type=Path, default=DEFAULT_LOCAL_ROOT)
    args = parser.parse_args()

    askpass = Path(r"D:\model\fabPM\piptmp") / f"askpass_sync_{os.getpid()}.cmd"
    env = make_ssh_env(args.password, askpass)
    try:
        remote_map = list_remote_ready(args.host, args.port, env, args.batches)
        tasks: list[tuple[str, list[str]]] = []
        for b in args.batches:
            remote_eps = remote_map.get(b, [])
            local_b = args.local_root / b
            todo = [ep for ep in remote_eps if not is_ep_complete(local_b / ep)]
            print(f"{b}: remote_ready={len(remote_eps)}, already_local={len(remote_eps)-len(todo)}, todo={len(todo)}", flush=True)
            for i in range(0, len(todo), args.chunk_size):
                tasks.append((b, todo[i : i + args.chunk_size]))

        if not tasks:
            print("Nothing to sync.", flush=True)
            return 0

        total_eps = sum(len(x[1]) for x in tasks)
        done_eps = 0
        total_bytes = 0
        errors: list[str] = []
        lock = threading.Lock()
        t0 = time.time()
        wid_counter = 0

        def run_one(item: tuple[str, list[str]]):
            nonlocal wid_counter
            b, eps = item
            with lock:
                wid_counter += 1
                wid = wid_counter
            return b, sync_chunk_with_retry(b, eps, args.host, args.port, env, args.local_root, wid)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, item) for item in tasks]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    b, (ok_cnt, nbytes, errs) = fut.result()
                    with lock:
                        done_eps += ok_cnt
                        total_bytes += nbytes
                        errors.extend(errs)
                        dt = max(time.time() - t0, 0.1)
                        mb_s = (total_bytes / 1e6) / dt
                        print(f"[{b}] synced {done_eps}/{total_eps} eps | {total_bytes/1e9:.2f} GB | avg {mb_s:.2f} MB/s", flush=True)
                except Exception as exc:
                    with lock:
                        errors.append(str(exc))
                        print(f"CHUNK ERROR: {exc}", flush=True)

        print(f"SYNC DONE: {done_eps}/{total_eps} eps in {time.time()-t0:.1f}s, {total_bytes/1e9:.2f} GB, errors={len(errors)}", flush=True)
        for e in errors[:20]:
            print("  ERR:", e, flush=True)
        return 1 if errors else 0
    finally:
        askpass.unlink(missing_ok=True)
        shutil.rmtree(STAGING_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
