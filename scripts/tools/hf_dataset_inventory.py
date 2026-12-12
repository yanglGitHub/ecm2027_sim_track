"""统计 ECM2027 HF 数据集各目录当前文件数与总大小（2026-12 实查）。

用法：
    D:\\model\\fabPM\\.venv_win\\Scripts\\python.exe scripts/tools/hf_dataset_inventory.py
"""

from __future__ import annotations

import json
import sys
from typing import Any

import requests

REPO = "sgeaichallenge/ecm2027_sim_data"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
DIRS = [
    "Roco_ChamberTask/batch1",
    "Roco_ChamberTask/batch2",
    "Roco_ChamberTask/batch3",
    "Roco_ChamberTask/batch4",
    "Roco_ChamberTask_LeRobot_v30/batch1",
    "Roco_ChamberTask_LeRobot_v30/batch2",
    "Roco_ChamberTask_LeRobot_v30/batch3",
    "docker",
]


def list_tree(path: str, session: requests.Session) -> list[dict[str, Any]]:
    """分页拉取一个目录（递归）的全部条目。"""
    url = f"{API}/{path}"
    params: dict[str, Any] = {"recursive": "true", "limit": 1000}
    items: list[dict[str, Any]] = []
    while url:
        resp = session.get(url, params=params, timeout=120)
        resp.raise_for_status()
        page = resp.json()
        if isinstance(page, dict):
            page = [page]
        items.extend(page)
        link = resp.headers.get("Link", "")
        url = ""
        if 'rel="next"' in link:
            url = link.split(";")[0].strip().strip("<>")
        params = {}
    return items


def main() -> int:
    session = requests.Session()
    session.headers["User-Agent"] = "fabpm-inventory/1.0"

    meta = session.get(f"https://huggingface.co/api/datasets/{REPO}", timeout=60).json()
    print(f"repo={meta['id']} lastModified={meta['lastModified']} downloads={meta.get('downloads')}")
    print(f"private={meta.get('private')} gated={meta.get('gated')}")
    print("-" * 72)

    grand_files = 0
    grand_bytes = 0
    for d in DIRS:
        try:
            items = list_tree(d, session)
        except requests.HTTPError as exc:
            print(f"{d}\tERROR {exc.response.status_code}")
            continue
        files = [i for i in items if i.get("type") == "file"]
        total = sum(int(f.get("size") or 0) for f in files)
        grand_files += len(files)
        grand_bytes += total
        print(f"{d}\tfiles={len(files)}\tGB={total / 1024**3:.2f}")

        # 顶层子目录概览（LeRobot v30 / docker 才有意义）
        if not d.startswith("Roco_ChamberTask/"):
            subs = [i for i in items if i.get("type") == "directory" and i["path"].count("/") == d.count("/") + 1]
            for s in subs:
                print(f"    subdir {s['path']}")

    print("-" * 72)
    print(f"TOTAL files={grand_files} GB={grand_bytes / 1024**3:.2f} TB={grand_bytes / 1024**4:.2f}")

    out = "scripts/tools/hf_inventory_20261206.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"repo": REPO, "lastModified": meta["lastModified"], "files": grand_files, "bytes": grand_bytes}, fh, indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
