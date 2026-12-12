"""核查 ecm2027_real_data（真机数据集）的目录规模与内部文件结构。

用法：
    D:\\model\\fabPM\\.venv_win\\Scripts\\python.exe scripts/tools/hf_real_data_tree.py
"""

from __future__ import annotations

import requests

REPO = "sgeaichallenge/ecm2027_real_data"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"

session = requests.Session()
session.headers["User-Agent"] = "fabpm-real-tree/1.0"


def tree(path: str = "", recursive: bool = True) -> list[dict]:
    url = f"{API}/{path}" if path else API
    params: dict = {"recursive": "true" if recursive else "false", "limit": 1000}
    items: list[dict] = []
    while url:
        r = session.get(url, params=params, timeout=180)
        r.raise_for_status()
        page = r.json()
        items.extend(page if isinstance(page, list) else [page])
        link = r.headers.get("Link", "")
        url = link.split(";")[0].strip().strip("<>") if 'rel="next"' in link else ""
        params = {}
    return items


print("=== 1. 全仓库递归清点 ===")
all_items = tree()
files = [i for i in all_items if i.get("type") == "file"]
total = sum(int(f.get("size") or 0) for f in files)
print(f"files={len(files)} total={total / 1024**3:.2f} GiB")

print("\n=== 2. 顶层目录规模 ===")
top = tree(recursive=False)
for d in [i for i in top if i.get("type") == "directory"]:
    sub = [i for i in tree(d["path"]) if i.get("type") == "file"]
    s = sum(int(f.get("size") or 0) for f in sub)
    print(f"  {d['path']}\tfiles={len(sub)}\t{s / 1024**3:.2f} GiB")
for f in [i for i in top if i.get("type") == "file"]:
    print(f"  [file] {f['path']}\t{int(f.get('size') or 0) / 1024**3:.2f} GiB")

print("\n=== 3. 各类目录内部文件结构样例 ===")
shown: set[str] = set()
for d in [i for i in top if i.get("type") == "directory"]:
    prefix = d["path"].split("_")[0]
    if prefix in shown:
        continue
    shown.add(prefix)
    sub = tree(d["path"])
    print(f"\n-- {d['path']} (files={len([x for x in sub if x.get('type') == 'file'])}) --")
    for x in sub[:25]:
        kind = x.get("type")
        size = int(x.get("size") or 0) / 1024**2
        print(f"   [{kind}] {x['path'].split('/', 1)[-1]}\t{size:.2f} MiB")
