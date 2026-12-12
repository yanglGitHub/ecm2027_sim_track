"""Regenerate INDEX.md from the current workspace state.

Kept as a script (not an inline command) so the index can be rebuilt whenever
artefacts change, and so the file sizes in it are always truthful.

Layout after the 2026-11-24 tidy-up:
  root            -> 结论文档 + INDEX.md + 少量 pin 文件（不再放脚本）
  scripts/eval    -> ACT 评测 / 对照实验 / 验证
  scripts/teleop  -> 遥操作 / 底座标定 / 演示真值提取
  scripts/render  -> Windows 原生渲染时期的排查脚本（历史归档，本机已不本地渲染）
  scripts/env     -> 环境构建 / 依赖解析
  scripts/install -> wheel 获取与离线安装
  scripts/feishu  -> 飞书推送与云文档
  scripts/datagen -> 数据裁剪 / 导出 / 批量生成
  scripts/server  -> 远端服务器侧脚本（Slurm / 环境 / 冒烟）
  scripts/tools   -> 索引生成与工作区工具
  _archive/       -> 已退役脚本（不删除，可随时移回）
  offline_results -> 实测产物
  datasets        -> 已下载的 LeRobot v3.0 数据（900 条）
  dataset_samples -> 数据集样本与失败分析
  caches/         -> Isaac Sim / Warp / OptiX 缓存（可再生）
"""
import os

DROOT = r"D:\model\fabPM"

# 脚本分类目录 -> (标题, 一句话说明)
SCRIPT_GROUPS = [
    ("eval", "ACT 评测与验证",
     "官方 checkpoint 在真实 env 上的评测、归一化对照、动作/状态回放对照、判分逻辑验证。"),
    ("teleop", "遥操作与底座控制",
     "虚拟遥操作（GUI / device / assisted）、底座标定与几何测量、演示真值提取。"),
    ("render", "RTX 渲染与相机（历史归档）",
     "**本机已不再做本地渲染**，这些是 Windows 原生渲染时期的一次性排查脚本"
     "（最小复现、多视角、纹理缓存死锁对照），仅作追溯；现在的渲染/评测都在远端 Linux 跑。"),
    ("env", "环境构建与依赖解析",
     "在 Windows 原生进程内构建 ChamberServiceTask env、解析 lerobot / Kit 依赖链。"),
    ("install", "离线安装与 wheel 获取",
     "绕过 pip 解析器直接取 wheel / 装 wheel；**这些脚本要留在本机，重装环境时用得上**。"),
    ("feishu", "飞书通道",
     "推送通知、核查应用名称、写入云文档。"),
    ("datagen", "数据裁剪与导出",
     "LeRobot v3.0 数据集的子任务裁剪（clip_episodes.py）、裁剪结果独立审计（audit_step2_clips.py）、"
     "批量生成与校验。"),
    ("server", "远端服务器脚本",
     "投递到 Linux 服务器执行的环境安装、Slurm 提交与仿真冒烟脚本。"),
    ("tools", "工作区工具",
     "重建本索引、Bitahub/USTC 远端投递、报告生成、HF 数据清点。"),
]

# 目录级汇总（不逐文件列出）
BULK_DIRS = {
    ".venv_win": "Windows 原生 venv（torch 2.11.0+cu128 / Isaac Sim 6.0.1）",
    "win_wheels": "离线 wheel 仓库（可无网复装）",
    "caches": "Isaac Sim / Warp / OptiX 缓存（可再生）",
    "checkpoints": "模型检查点（官方 ACT checkpoint-40000、GR00T-N1.7-3B）",
    "ecm2027_sim_track": "仿真主仓库（含 .deps/IsaacLab 源码树、.git）",
    "dataset_samples": "数据集样本、失败分析脚本与产物",
    "datasets": "已下载的 LeRobot v3.0 数据（900 条 / 4 个 batch，见 ECM2027_dataset_analysis.md §11.3）",
    "offline_results": "实测产物（渲染图 / 录像 / json）",
    "scripts": "根目录脚本按用途分 9 类（见下）",
    "gr00t_4090_infra": "4090 集群 GR00T infra 工作区（见专门章节）",
    "_archive": "已退役脚本存档（见 _archive/README.md）",
}

# 需要逐文件展开的目录（这些是「工作区」而非「大块数据」，值得列全）
DETAILED_DIRS = [
    ("gr00t_4090_infra", "4090 集群 GR00T infra",
     "远程执行工具、GPU 基准、拓扑探测、资产核查脚本与实测记录。"
     "**核心文档：`infra_medical_4090.md`（10×4090）与 `infra_vilab_4090.md`（8×4090）**，"
     "同口径便于横向对比。"),
]


def walk_files(sub):
    """Recursively list files under DROOT/sub as (relpath, size, rel)."""
    out = []
    base = os.path.join(DROOT, sub)
    if not os.path.isdir(base):
        return out
    for root, dirs, files in os.walk(base):
        dirs.sort()
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, DROOT).replace(os.sep, "/")
            out.append((rel, kb(full), rel))
    return out


def kb(path):
    try:
        return os.path.getsize(path) / 1024.0
    except OSError:
        return 0.0


def fmt(k):
    return f"{k / 1024.0:.1f} MB" if k >= 1024 else f"{k:.1f} KB"


def dir_stats(name):
    total, count = 0, 0
    for root, _dirs, files in os.walk(os.path.join(DROOT, name)):
        for f in files:
            total += kb(os.path.join(root, f))
            count += 1
    return count, total


def section(title, entries, out, note=None):
    out.append(f"## {title}")
    out.append("")
    if note:
        out.append(note)
        out.append("")
    if not entries:
        out.append("_（空）_")
        out.append("")
        return
    for name, size, rel in entries:
        # 用尖括号包住目标路径：文件名里带 [] 时（如赛事邮件 .eml）普通链接会解析失败
        out.append(f"- [{name}](<{rel}>) — {fmt(size)}")
    out.append("")


def listdir_files(sub):
    out = []
    base = os.path.join(DROOT, sub)
    if not os.path.isdir(base):
        return out
    for entry in sorted(os.listdir(base)):
        full = os.path.join(base, entry)
        if os.path.isfile(full):
            rel = f"{sub}/{entry}" if sub else entry
            out.append((entry, kb(full), rel.replace(os.sep, "/")))
    return out


def main():
    docs, pins = [], []
    for entry in sorted(os.listdir(DROOT)):
        full = os.path.join(DROOT, entry)
        if not os.path.isfile(full):
            continue
        if entry.endswith(".md"):
            docs.append((entry, kb(full), entry))
        elif entry.endswith((".py", ".ps1")):
            # 根目录不应再有脚本；万一有，单独列出来提醒归位
            pins.append((entry + "（未归类，请移入 scripts/）", kb(full), entry))
        else:
            pins.append((entry, kb(full), entry))

    out = [
        "# fabPM 工作区索引",
        "",
        "> 自动生成（`scripts/tools/win_rebuild_index.py`）。文件大小取自磁盘实际值。",
        "> 最近一次目录整理：2026-11-24（脚本按用途收进 `scripts/`，退役脚本移入 `_archive/`）。",
        "",
        f"> 文档 {len(docs)} 个 · 根目录其他文件 {len(pins)} 个 "
        f"· 脚本目录 7 类 · 实测产物 {len(listdir_files('offline_results'))} 个",
        "",
        "## 顶层目录",
        "",
        "| 目录 | 文件数 | 大小 | 说明 |",
        "| --- | --- | --- | --- |",
    ]
    for name, desc in BULK_DIRS.items():
        if not os.path.isdir(os.path.join(DROOT, name)):
            continue
        count, total = dir_stats(name)
        out.append(f"| `{name}/` | {count} | {fmt(total)} | {desc} |")
    out.append("")

    out.append("## 脚本分类一览")
    out.append("")
    out.append("| 目录 | 脚本数 | 用途 |")
    out.append("| --- | --- | --- |")
    for sub, _title, desc in SCRIPT_GROUPS:
        files = listdir_files(os.path.join("scripts", sub))
        out.append(f"| `scripts/{sub}/` | {len(files)} | {desc} |")
    out.append("")

    section("文档", docs, out)

    for sub, title, desc in SCRIPT_GROUPS:
        files = listdir_files(os.path.join("scripts", sub))
        section(f"脚本 · {title}（scripts/{sub}/）", files, out, note=desc)

    section("实测产物（offline_results）", listdir_files("offline_results"), out)

    for sub, title, desc in DETAILED_DIRS:
        files = walk_files(sub)
        if not files:
            continue
        # Put the top-level .md first: it is the entry point.
        md_top = [e for e in files if e[0].count("/") == 1 and e[0].endswith(".md")]
        rest = [e for e in files if e not in md_top]
        section(f"{title}（{sub}/）", md_top, out, note=desc)
        if rest:
            section(f"{title} · 脚本与工具（{sub}/）", rest, out)

    section(
        "其他根文件",
        pins,
        out,
        note="pin / 需求清单 / 赛事邮件原文，均为文档引用的长期资料。",
    )

    archive = listdir_files("_archive")
    probes_dir = os.path.join(DROOT, "_archive", "probes")
    if os.path.isdir(probes_dir):
        for n in sorted(os.listdir(probes_dir)):
            full = os.path.join(probes_dir, n)
            if os.path.isfile(full):
                archive.append((n, kb(full), f"_archive/probes/{n}"))

    section(
        "已退役脚本（_archive）",
        archive,
        out,
        note="一次性探针、早期相机/渲染试错、依赖安装迭代脚本、GR00T 探查脚本。**未删除**，"
             "移回 `scripts/<对应分类>/` 即可恢复（详见 `_archive/README.md`）。",
    )

    path = os.path.join(DROOT, "INDEX.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    total_scripts = sum(
        len(listdir_files(os.path.join("scripts", s))) for s, _t, _d in SCRIPT_GROUPS
    )
    print(f"WROTE {path} ({kb(path):.1f} KB, {len(out)} lines)")
    print(f"  docs={len(docs)} scripts={total_scripts} pins={len(pins)} archive={len(archive)}")


if __name__ == "__main__":
    main()
