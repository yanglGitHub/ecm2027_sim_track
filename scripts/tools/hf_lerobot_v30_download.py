"""Fast, resumable multi-stream downloader for Roco_ChamberTask_LeRobot_v30 via curl.exe."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

REPO_ID = "sgeaichallenge/ecm2027_sim_data"
BASE_PREFIX = "Roco_ChamberTask_LeRobot_v30"
DEFAULT_OUT = Path(r"D:\model\fabPM\datasets\lerobot_v30")
API_BASE = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"
DL_BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"


def list_episode_files(ep_path: str) -> list[dict]:
    url = f"{API_BASE}/{ep_path}?recursive=true&limit=100"
    for attempt in range(4):
        try:
            r = httpx.get(url, timeout=30)
            r.raise_for_status()
            return [
                {"path": x["path"], "size": int(x.get("size", 0))}
                for x in r.json()
                if x.get("type") == "file"
            ]
        except Exception:
            time.sleep(1 + attempt)
    raise RuntimeError(f"Failed to list {ep_path}")


def build_manifest(batches: list[str], manifest_path: Path) -> list[dict]:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        wanted = tuple(f"{BASE_PREFIX}/{b}/" for b in batches)
        filtered = [x for x in data if x["path"].startswith(wanted)]
        if filtered:
            return filtered

    ep_dirs: list[str] = []
    for b in batches:
        r = httpx.get(f"{API_BASE}/{BASE_PREFIX}/{b}", timeout=30)
        r.raise_for_status()
        ep_dirs.extend(x["path"] for x in r.json() if x.get("type") == "directory")

    print(f"Listing files across {len(ep_dirs)} episodes...", flush=True)
    all_files: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, files in enumerate(ex.map(list_episode_files, ep_dirs), 1):
            all_files.extend(files)
            if i % 50 == 0 or i == len(ep_dirs):
                print(f"  listed {i}/{len(ep_dirs)} episodes ({len(all_files)} files)", flush=True)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(all_files, indent=2), encoding="utf-8")
    return all_files


def download_one(item: dict, out_dir: Path) -> tuple[str, int, str]:
    rel = item["path"]
    expected = item["size"]
    dst = out_dir / rel
    if dst.exists() and dst.stat().st_size == expected:
        return ("skip", expected, rel)

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    url = f"{DL_BASE}/{rel}"

    cmd = [
        "curl.exe",
        "-sSL",
        "--retry", "3",
        "--retry-delay", "2",
        "--connect-timeout", "20",
        "-C", "-",
        "-o", str(part),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode == 0 and part.exists() and part.stat().st_size == expected:
        if dst.exists():
            dst.unlink()
        part.replace(dst)
        return ("ok", expected, rel)

    got = part.stat().st_size if part.exists() else 0
    return ("err", got, f"{rel} (rc={res.returncode}, got={got}, exp={expected})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", nargs="+", default=["batch3", "batch1"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    manifest_path = args.out / f"manifest_{'_'.join(args.batches)}.json"
    items = build_manifest(args.batches, manifest_path)
    total_bytes = sum(x["size"] for x in items)
    print(f"Total target: {len(items)} files, {total_bytes / 1e9:.2f} GB, workers={args.workers}", flush=True)

    done_bytes = 0
    done_files = 0
    errors: list[str] = []
    lock = threading.Lock()
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_one, item, args.out) for item in items]
        for fut in concurrent.futures.as_completed(futs):
            status, sz, info = fut.result()
            with lock:
                done_files += 1
                if status in ("ok", "skip"):
                    done_bytes += sz
                else:
                    errors.append(info)
                if done_files % 50 == 0 or done_files == len(items):
                    elapsed = max(time.time() - t0, 1e-3)
                    mbps = done_bytes / 1e6 / elapsed
                    pct = 100.0 * done_bytes / max(total_bytes, 1)
                    print(
                        f"[{done_files}/{len(items)}] {done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB "
                        f"({pct:.1f}%) | avg {mbps:.2f} MB/s | err={len(errors)}",
                        flush=True,
                    )

    if errors:
        print(f"Completed with {len(errors)} errors (first 5):", flush=True)
        for e in errors[:5]:
            print(" ", e, flush=True)
        return 1
    print("ALL DOWNLOADS VERIFIED OK.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
