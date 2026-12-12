#!/usr/bin/env python3
"""Build a training-report snapshot for run_step2_400_base (400 episodes, official base start).

Runs ON the BitaHub box. Emits logs/run_step2_400_base_snapshot.json, which
scripts/tools/gen_train_report_html.py consumes to render the HTML dashboard.

Compared with piptmp/bh_snapshot_fix.sh (the 12/10 version) this one:
  * parameterises run name / dataset / max_steps instead of hard-coding them
  * records run_meta.start_from + start_kind so the report can never silently
    claim the wrong starting weights (the exact mistake made on 2026-12-12)
  * derives dataset_info / data_budget from the dataset + log instead of literals
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from torchcodec.decoders import VideoDecoder

WORK = Path("/训练数据/gr00t_galbot")
RUN = "run_step2_400_base"
DS = WORK / "dataset/galbot_v21_step2_400"
VAL = WORK / "dataset/galbot_v21_step2_400_val"
MAX_STEPS = 3000
START_FROM = "/训练数据/gr00t_galbot/checkpoints/GR00T-N1.7-3B"
START_KIND = "base"  # "base" = official nvidia/GR00T-N1.7-3B, "warm" = a previous run's checkpoint

log_path = WORK / f"logs/{RUN}.log"
log_txt = log_path.read_text(errors="replace").replace("\r", "\n")

# ---------- 1. loss curve ----------
loss_pts = []
step_idx = 0
for line in log_txt.splitlines():
    if "'loss':" in line and "'grad_norm':" in line:
        m_loss = re.search(r"'loss':\s*([0-9.eE+-]+)", line)
        m_gn = re.search(r"'grad_norm':\s*([0-9.eE+-]+)", line)
        m_lr = re.search(r"'learning_rate':\s*([0-9.eE+-]+)", line)
        if m_loss:
            step_idx += 10
            loss_pts.append(
                {
                    "step": step_idx,
                    "loss": float(m_loss.group(1)),
                    "grad_norm": float(m_gn.group(1)) if m_gn else None,
                    "lr": float(m_lr.group(1)) if m_lr else None,
                }
            )

prog = re.findall(r"(\d+)/%d \[([^\]]+)\]" % MAX_STEPS, log_txt)
latest_step, latest_bar = (int(prog[-1][0]), prog[-1][1]) if prog else (0, "")

# Step time: tqdm renders either "1.23it/s" (iterations per second) or "1.48s/it"
# (seconds per iteration) depending on rate/version. Handle both, and only look at
# the training progress bar -- "Loading checkpoint shards: ... 2.88s/it" lines would
# otherwise poison the percentiles (they measure shard loading, not a training step).
sts: list[float] = []
for m in re.finditer(r"(\d+)/%d \[[^\]]*?,\s*([0-9.]+)(it/s|s/it)\]" % MAX_STEPS, log_txt):
    val = float(m.group(2))
    if val <= 0:
        continue
    sts.append(1.0 / val if m.group(3) == "it/s" else val)
sts_sorted = sorted(sts)


def pct(v: float) -> float | None:
    if not sts_sorted:
        return None
    return sts_sorted[min(len(sts_sorted) - 1, int(len(sts_sorted) * v))]


# ---------- 2. dataset facts (no literals) ----------
tbl = pq.read_table(DS / "data/chunk-000/episode_000000.parquet")
states = np.stack(tbl["observation.state"].to_pylist()).astype(np.float32)
actions = np.stack(tbl["action"].to_pylist()).astype(np.float32)
info_meta = json.loads((DS / "meta/info.json").read_text())
tasks = [json.loads(l)["task"] for l in (DS / "meta/tasks.jsonl").read_text().splitlines() if l.strip()]

val_eps = val_frames = 0
if (VAL / "meta/info.json").is_file():
    vinfo = json.loads((VAL / "meta/info.json").read_text())
    val_eps, val_frames = int(vinfo["total_episodes"]), int(vinfo["total_frames"])

# data_budget: mirrors ShardedSingleStepDataset.shard_dataset
act_h = 40
_ep_lines = [ln for ln in (DS / "meta/episodes.jsonl").read_text().splitlines() if ln.strip()]
total_ts = int(sum(max(0, int(r["length"]) - act_h + 1) for r in map(json.loads, _ep_lines)))
m_shard = re.search(r"Generated (\d+) shards", log_txt)
n_shards = int(m_shard.group(1)) if m_shard else 0
m_tot = re.search(r"Total steps:\s*(\d+),\s*average shard length:\s*([0-9.]+)", log_txt)
if m_tot:
    total_ts = int(m_tot.group(1))
    avg_shard = float(m_tot.group(2))
else:
    avg_shard = (total_ts / n_shards) if n_shards else 0.0
num_shards_per_epoch = 200
samples_per_epoch = num_shards_per_epoch * avg_shard

# ---------- 3. training sample ----------
t_anchor = 45
action_chunk = actions[t_anchor : min(len(actions), t_anchor + 40)]
state_vec = states[t_anchor]


def b64_img(arr: np.ndarray, max_w: int = 320) -> str:
    im = Image.fromarray(arr)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


cams = {
    "head_camera": "observation.images.first_person_camera_rgb",
    "left_wrist_camera": "observation.images.left_hand_camera_rgb",
    "right_wrist_camera": "observation.images.right_hand_camera_rgb",
}
key_indices = [0, t_anchor, len(states) // 2, len(states) - 1]
sample_frames = {}
for cname, vkey in cams.items():
    vp = DS / f"videos/chunk-000/{vkey}/episode_000000.mp4"
    dec = VideoDecoder(str(vp), device="cpu", dimension_order="NHWC", num_ffmpeg_threads=1)
    arrs = dec.get_frames_at(indices=key_indices).data.numpy()
    sample_frames[cname] = {
        "shape": list(arrs[0].shape),
        "frames": [{"idx": int(i), "img": b64_img(a)} for i, a in zip(key_indices, arrs)],
    }

# ---------- 4. telemetry ----------
mem_csv = WORK / f"logs/hostmem_{RUN}.csv"
mem_series: list[list[int]] = []
if mem_csv.exists():
    for ln in mem_csv.read_text().splitlines():
        p = ln.split(",")
        if len(p) == 2 and p[1].strip().isdigit():
            mem_series.append([int(p[0]), int(p[1])])

vram_csv = WORK / f"logs/vram_{RUN}.csv"
peak_vram, powers, utils = 0, [], []
if vram_csv.exists():
    for ln in vram_csv.read_text().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 5 and p[2].isdigit():
            peak_vram = max(peak_vram, int(p[2]))
            try:
                powers.append(float(p[3]))
                utils.append(int(p[4]))
            except ValueError:
                pass

MEM_LIMIT = int(open("/sys/fs/cgroup/memory.max").read().strip())
mem_peak = max((m for _, m in mem_series), default=0)

oom_kill = 0
for ln in Path("/sys/fs/cgroup/memory.events").read_text().splitlines():
    if ln.startswith("oom_kill"):
        oom_kill = int(ln.split()[1])

out = {
    "run_name": RUN,
    "task_prompt": tasks[0] if tasks else "",
    "max_steps": MAX_STEPS,
    "run_meta": {
        "start_from": START_FROM,
        "start_kind": START_KIND,
        "dataset_path": str(DS),
        "script": "/训练数据/gr00t_galbot/scripts/run_step2_400_base.sh",
    },
    "dataset_info": {
        "train_episodes": info_meta["total_episodes"],
        "train_frames": info_meta["total_frames"],
        "val_episodes": val_eps,
        "val_frames": val_frames,
        "fps": info_meta["fps"],
    },
    "latest_progress": {"step": latest_step, "bar": latest_bar},
    "loss_curve": loss_pts,
    "data_budget": {
        "total_timesteps": total_ts,
        "num_shards": n_shards,
        "avg_shard_len": avg_shard,
        "num_shards_per_epoch": num_shards_per_epoch,
        "action_horizon": act_h,
        "episode_sampling_rate": 0.25,
        "shard_size": 256,
        "samples_per_epoch": samples_per_epoch,
        "train_frames_raw": info_meta["total_frames"],
        "train_episodes": info_meta["total_episodes"],
    },
    "telemetry": {
        "step_time_p50": pct(0.5),
        "step_time_p90": pct(0.9),
        "step_time_max": max(sts) if sts else None,
        "n_step_samples": len(sts),
        "peak_vram_mib": peak_vram,
        "avg_power_w": round(sum(powers) / len(powers), 1) if powers else None,
        "avg_util_pct": round(sum(utils) / len(utils), 1) if utils else None,
        "host_mem_peak_bytes": mem_peak,
        "host_mem_limit_bytes": MEM_LIMIT,
        "host_mem_peak_pct": round(100.0 * mem_peak / MEM_LIMIT, 1) if MEM_LIMIT else None,
        "oom_kill_count": oom_kill,
        "host_mem_series": mem_series[:: max(1, len(mem_series) // 300)],
    },
    "sample": {
        "episode_index": 0,
        "episode_length": len(states),
        "anchor_step": t_anchor,
        "state_20d": state_vec.tolist(),
        "action_chunk_40x24": action_chunk.tolist(),
        "cameras": sample_frames,
    },
}

out_path = WORK / f"logs/{RUN}_snapshot.json"
out_path.write_text(json.dumps(out))
print(f"WROTE {out_path} size={out_path.stat().st_size}")
print(f"  step={latest_step}/{MAX_STEPS} loss_pts={len(loss_pts)}")
print(f"  start_kind={START_KIND} start_from={START_FROM}")
print(f"  data: episodes={info_meta['total_episodes']} frames={info_meta['total_frames']} val={val_eps}")
print(f"  budget: total_ts={total_ts} shards={n_shards} avg_shard={avg_shard:.2f} samples_per_epoch={samples_per_epoch:.0f}")
print(f"  step_time p50={pct(0.5)} p90={pct(0.9)}")
print(f"  vram_peak={peak_vram} MiB power={out['telemetry']['avg_power_w']}W util={out['telemetry']['avg_util_pct']}%")
print(f"  host_mem_peak={mem_peak/2**30:.1f} GiB / {MEM_LIMIT/2**30:.1f} GiB oom_kill={oom_kill}")
