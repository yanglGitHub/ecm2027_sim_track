# scripts/tools

跨机器/跨实验的**可复用运维工具**。这里只放会反复使用、值得做版本管理的脚本；一次性诊断脚本仍留在工作区 `D:\model\fabPM\scripts\tools\`（不纳入任何仓库）。

---

## 分组

### 远端执行与传输（BitaHub 公有云）

| 脚本 | 用途 |
|---|---|
| `bh_run.py` | 在 BitaHub devmachine 上执行远端 shell 脚本。自动读 `bitacli devmachine get` 的实时端口与密码 |
| `bh_push.py` | 推送本地文件到远端（base64 编码，二进制安全） |
| `bh_get.py` | 从远端取回文件 |
| `bh_sync_workspace.py` | 同步整个工作区到远端 |
| `bh_train_from_local.py` | 本地发起一次远端训练 |

### 远端执行（USTC 内网）

| 脚本 | 用途 |
|---|---|
| `ustc_run.py` | 在 `a100` / `vilab` / `medical` 上执行远端脚本（密钥认证） |

### 训练报告

| 脚本 | 用途 |
|---|---|
| `bh_snapshot_split.py` | 在训练机上采集快照 JSON（loss 曲线、步时、显存、数据预算、相机样张）。run 名/数据集/步数/embodiment id 全部来自参数 |
| `bh_snapshot_400.py` | 早期固定 run 的版本，保留作对照 |
| `gen_train_report_html.py` | 本机 CPU 渲染 HTML 报告。**参数化后可复用于任意 run**，但每次生成后必须做「说错话」grep 自检 |

> ⚠️ 报告模板历史上有硬编码残留（曾把 `id=22` / `1,620.5M` / `GradCkpt ON` 写死）。现在关键字段从快照 `run_meta` 读取，但**每次生成后仍必须 grep 验证一遍**上一轮的陈旧数字是否已消失。

### 数据集下载与清点

| 脚本 | 用途 |
|---|---|
| `hf_dataset_inventory.py` / `hf_dataset_detail.py` | HuggingFace 数据集清点 |
| `hf_dataset_verify.py` | 下载完整性校验 |
| `hf_lerobot_v30_download.py` | LeRobot v3.0 数据集下载 |
| `hf_real_data_probe.py` / `hf_real_data_tree.py` | 真实数据探测与目录树 |
| `win_sync_bitahub_lerobot.py` | 本地 → BitaHub 的 LeRobot 数据同步 |

### 本机运维

| 脚本 | 用途 |
|---|---|
| `win_rebuild_index.py` | 重建工作区 `INDEX.md`（文档 + 脚本全量索引） |
| `win_keep_awake_ac.ps1` / `win_keep_awake_ac_revert.ps1` | 长时间训练期间防止本机休眠 / 恢复 |

---

## 使用约定

1. **远端长任务一律 `nohup setsid ... > log 2>&1` 启动**，不要在前台跑 `torchrun`。
   原因：`tqdm` 进度条持续写 stdout，一旦本地不再读取管道，远端进程会阻塞在 `write()` 上，表现为 SSH 永久无响应。
2. 远端 SSH 端口**每次重启都会变**，永远重新读 `bitacli devmachine get <id>`，不要复用旧值。
3. 一次性排查脚本不要放这里——放工作区 `scripts/tools/`，不纳入版本管理。
