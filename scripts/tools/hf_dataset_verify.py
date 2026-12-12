"""核对 ECM2027 数据集关键变化：episode 数、v30/batch2 的 state 是否退化、docker 清单。

用法：
    D:\\model\\fabPM\\.venv_win\\Scripts\\python.exe scripts/tools/hf_dataset_verify.py
"""

from __future__ import annotations

import json

import requests

REPO = "sgeaichallenge/ecm2027_sim_data"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RAW = f"https://huggingface.co/datasets/{REPO}/raw/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

session = requests.Session()
session.headers["User-Agent"] = "fabpm-verify/1.0"


def tree(path: str) -> list[dict]:
    url = f"{API}/{path}"
    params: dict = {"recursive": "true", "limit": 1000}
    items: list[dict] = []
    while url:
        r = session.get(url, params=params, timeout=120)
        r.raise_for_status()
        page = r.json()
        items.extend(page if isinstance(page, list) else [page])
        link = r.headers.get("Link", "")
        url = link.split(";")[0].strip().strip("<>") if 'rel="next"' in link else ""
        params = {}
    return items


def episodes(path: str) -> list[str]:
    """返回某 v30 批次下的 episode 目录名。"""
    return sorted(
        i["path"].rsplit("/", 1)[-1]
        for i in tree(path)
        if i.get("type") == "directory" and i["path"].count("/") == path.count("/") + 1
    )


def check_stats(batch: str, ep: str) -> dict:
    """读取 stats.json，判断 observation.state 是否退化（min==max）。"""
    r = session.get(f"{RAW}/Roco_ChamberTask_LeRobot_v30/{batch}/{ep}/meta/stats.json", timeout=120)
    r.raise_for_status()
    st = r.json()
    out: dict = {"episode": ep, "batch": batch, "keys": sorted(st.keys())}
    for key in ("observation.state", "action"):
        if key in st:
            mn = st[key].get("min")
            mx = st[key].get("max")
            n = len(mn) if isinstance(mn, list) else 1
            same = sum(1 for a, b in zip(mn, mx) if a == b) if isinstance(mn, list) else int(mn == mx)
            out[key] = {"dim": n, "degenerate_dims": same}
    return out


def main() -> None:
    print("=== 1. 各目录 episode 数 ===")
    for d in ("Roco_ChamberTask_LeRobot_v30/batch1", "Roco_ChamberTask_LeRobot_v30/batch2", "Roco_ChamberTask_LeRobot_v30/batch3"):
        eps = episodes(d)
        files = [i for i in tree(d) if i.get("type") == "file"]
        per = len(files) / len(eps) if eps else 0
        print(f"{d}: episodes={len(eps)} files={len(files)} files/episode={per:.2f}")

    print("\n=== 2. v30 各批次 state 是否退化（抽 2 条）===")
    for batch in ("batch1", "batch2", "batch3"):
        eps = episodes(f"Roco_ChamberTask_LeRobot_v30/{batch}")
        for ep in eps[:2]:
            print(json.dumps(check_stats(batch, ep), ensure_ascii=False))

    print("\n=== 3. v30/batch2 info.json ===")
    eps2 = episodes("Roco_ChamberTask_LeRobot_v30/batch2")
    if eps2:
        r = session.get(f"{RAW}/Roco_ChamberTask_LeRobot_v30/batch2/{eps2[0]}/meta/info.json", timeout=120)
        info = r.json()
        keep = {k: info.get(k) for k in ("codebase_version", "robot_type", "total_episodes", "total_frames", "fps")}
        keep["features"] = {k: {"dtype": v.get("dtype"), "shape": v.get("shape")} for k, v in info.get("features", {}).items()}
        print(json.dumps(keep, ensure_ascii=False, indent=2))

    print("\n=== 4. docker 目录清单 ===")
    for i in tree("docker"):
        if i.get("type") == "file":
            print(f"{i['path']}\t{i.get('size', 0) / 1024**3:.2f} GiB")

    print("\n=== 5. raw batch1/batch2 文件后缀与数量 ===")
    for d in ("Roco_ChamberTask/batch1", "Roco_ChamberTask/batch2", "Roco_ChamberTask/batch3", "Roco_ChamberTask/batch4"):
        files = [i for i in tree(d) if i.get("type") == "file"]
        sizes = sorted(int(f.get("size") or 0) for f in files)
        print(
            f"{d}: n={len(files)} min={sizes[0] / 1024**3:.2f}GiB "
            f"median={sizes[len(sizes) // 2] / 1024**3:.2f}GiB max={sizes[-1] / 1024**3:.2f}GiB"
        )


if __name__ == "__main__":
    main()
