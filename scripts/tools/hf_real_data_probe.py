"""核查 sgeaichallenge 账号下 ecm2027_real_data 与 v30/batch2 README 等补充信息。

用法：
    D:\\model\\fabPM\\.venv_win\\Scripts\\python.exe scripts/tools/hf_real_data_probe.py
"""

from __future__ import annotations

import json

import requests

session = requests.Session()
session.headers["User-Agent"] = "fabpm-real-probe/1.0"


def get(url: str, **kw) -> requests.Response:
    return session.get(url, timeout=120, **kw)


print("=== 1. ecm2027_real_data 元信息 ===")
r = get("https://huggingface.co/api/datasets/sgeaichallenge/ecm2027_real_data")
print("HTTP", r.status_code)
if r.status_code == 200:
    m = r.json()
    print(json.dumps({k: m.get(k) for k in ("id", "lastModified", "private", "gated", "downloads", "likes", "tags")}, ensure_ascii=False, indent=2))

print("\n=== 2. ecm2027_real_data 顶层结构 ===")
r = get("https://huggingface.co/api/datasets/sgeaichallenge/ecm2027_real_data/tree/main")
print("HTTP", r.status_code)
if r.status_code == 200:
    for i in r.json():
        print(f"  [{i.get('type')}] {i['path']}\t{int(i.get('size') or 0)}")

print("\n=== 3. ecm2027_real_data README ===")
r = get("https://huggingface.co/datasets/sgeaichallenge/ecm2027_real_data/raw/main/README.md")
print("HTTP", r.status_code)
if r.status_code == 200:
    print(r.text[:4000])

print("\n=== 4. v30/batch2 README ===")
r = get("https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data/raw/main/Roco_ChamberTask_LeRobot_v30/batch2/README.md")
print("HTTP", r.status_code)
if r.status_code == 200:
    print(r.text[:4000])

print("\n=== 5. v30/batch2 conversion_report.json 样例 ===")
r = get("https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data/raw/main/Roco_ChamberTask_LeRobot_v30/batch2/ChamberServiceTask_1792554403175855/conversion_report.json")
print("HTTP", r.status_code)
if r.status_code == 200:
    print(json.dumps(r.json(), ensure_ascii=False, indent=2)[:3000])

print("\n=== 6. ecm2027_sim_data 提交历史（最近 25 条）===")
r = get("https://huggingface.co/api/datasets/sgeaichallenge/ecm2027_sim_data/commits/main?limit=25")
print("HTTP", r.status_code)
if r.status_code == 200:
    for c in r.json():
        print(f"  {c.get('date')}\t{c.get('title', '')[:90]}")
