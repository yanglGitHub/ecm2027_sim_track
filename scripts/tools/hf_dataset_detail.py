"""细查 v30/batch2 的文件构成、raw batch2 归档内容，以及 sgeaichallenge 账号下的其他仓库。

用法：
    D:\\model\\fabPM\\.venv_win\\Scripts\\python.exe scripts/tools/hf_dataset_detail.py
"""

from __future__ import annotations

import io
import json
import tarfile

import requests

REPO = "sgeaichallenge/ecm2027_sim_data"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

session = requests.Session()
session.headers["User-Agent"] = "fabpm-detail/1.0"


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


def top_dirs(path: str) -> list[str]:
    """只取某目录的直接子目录名。"""
    url = f"{API}/{path}"
    params: dict = {"recursive": "false", "limit": 1000}
    out: list[str] = []
    while url:
        r = session.get(url, params=params, timeout=120)
        r.raise_for_status()
        page = r.json()
        out.extend(i["path"] for i in page if i.get("type") == "directory")
        link = r.headers.get("Link", "")
        url = link.split(";")[0].strip().strip("<>") if 'rel="next"' in link else ""
        params = {}
    return out


print("=== 1. v30/batch2 顶层结构 ===")
subs = top_dirs("Roco_ChamberTask_LeRobot_v30/batch2")
print(f"直接子目录数={len(subs)}")
print("前 20 个:", subs[:20])

print("\n=== 2. v30/batch2 全部文件（按路径前缀归类）===")
files2 = [i for i in tree("Roco_ChamberTask_LeRobot_v30/batch2") if i.get("type") == "file"]
print(f"files={len(files2)}")
groups: dict[str, list[int]] = {}
for f in files2:
    rel = f["path"].split("Roco_ChamberTask_LeRobot_v30/batch2/", 1)[-1]
    parts = rel.split("/")
    key = "/".join(parts[:2]) if len(parts) > 1 else parts[0]
    groups.setdefault(key, []).append(int(f.get("size") or 0))
for k in sorted(groups):
    v = groups[k]
    print(f"  {k}\tn={len(v)}\t{sum(v) / 1024**3:.2f} GiB")

print("\n=== 3. v30/batch2 根级 meta 文件内容 ===")
for name in ("meta/info.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet"):
    r = session.get(f"{RESOLVE}/Roco_ChamberTask_LeRobot_v30/batch2/{name}", timeout=300)
    print(f"  {name}: HTTP {r.status_code} size={len(r.content)}")
    if r.status_code == 200 and name.endswith(".json"):
        info = r.json()
        keep = {k: info.get(k) for k in ("codebase_version", "robot_type", "total_episodes", "total_frames", "fps", "chunks_size", "data_files_size_in_mb")}
        keep["features"] = {k: {"dtype": v.get("dtype"), "shape": v.get("shape")} for k, v in info.get("features", {}).items()}
        print(json.dumps(keep, ensure_ascii=False, indent=2))

print("\n=== 4. v30/batch1 顶层结构（对照）===")
subs1 = top_dirs("Roco_ChamberTask_LeRobot_v30/batch1")
print(f"直接子目录数={len(subs1)}  前 5 个: {subs1[:5]}")

print("\n=== 5. raw batch2 归档内部结构（下载最小的一个）===")
raw2 = [i for i in tree("Roco_ChamberTask/batch2") if i.get("type") == "file"]
small = min(raw2, key=lambda f: int(f.get("size") or 0))
print(f"下载 {small['path']} ({int(small['size']) / 1024**2:.1f} MiB)")
resp = session.get(f"{RESOLVE}/{small['path']}", timeout=600)
resp.raise_for_status()
with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
    for m in tf.getmembers():
        print(f"  {m.name}\t{m.size / 1024**2:.1f} MiB")

print("\n=== 6. sgeaichallenge 账号下的全部仓库 ===")
for kind in ("datasets", "models", "spaces"):
    r = session.get(f"https://huggingface.co/api/{kind}?author=sgeaichallenge&full=false", timeout=120)
    print(f"{kind}:", json.dumps([x["id"] for x in r.json()], ensure_ascii=False))

print("\n=== 7. ecm27_sim_track 模型仓库文件 ===")
r = session.get("https://huggingface.co/api/models/sgeaichallenge/ecm27_sim_track/tree/main?recursive=true", timeout=120)
if r.status_code == 200:
    for i in r.json():
        if i.get("type") == "file":
            print(f"  {i['path']}\t{int(i.get('size') or 0) / 1024**2:.1f} MiB")
else:
    print(f"  HTTP {r.status_code}")
