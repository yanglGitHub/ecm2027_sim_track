#!/usr/bin/env python3
"""Decompose GR00T flow-matching val_loss into (horizon x action-dim) inside stage2-eval.

Reproduces the exact training flow-matching MSE objective (`raw_mse` in eval mode)
over a validation (and optional train) split, decomposing error across:
  - 5 action groups: left_arm (0:9), right_arm (9:18), left_hand (18), right_hand (19), wheels (20:24)
  - 40 horizon steps (h=0..39, including h39/h0 tail-growth ratio)
  - per-dim loss / Var(a) ratio (>1.0 indicates worse than constant mean baseline)

Supports both self-contained checkpoints (with statistics.json in ckpt/) and
save_only_model checkpoints (with statistics.json in ckpt/../processor/).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

log = logging.getLogger("val_loss_eval")


def _load_modality_cfg(mod_path: Path | None) -> None:
    if mod_path and mod_path.is_file():
        spec = importlib.util.spec_from_file_location("galbot_config", str(mod_path))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)


def _prepare_ckpt_dir(ckpt: Path, backbone_override: str | None) -> tuple[Path, Path | None]:
    """Ensure processor JSONs and valid backbone path exist; return (load_dir, tmp_dir_to_clean)."""
    proc_files = ("statistics.json", "embodiment_id.json", "processor_config.json")
    need_proc_link = any(
        not (ckpt / fn).is_file() and (ckpt.parent / "processor" / fn).is_file()
        for fn in proc_files
    )
    cfg_path = ckpt / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    need_bb_rewrite = bool(backbone_override and cfg_data.get("model_name") != backbone_override)

    if not need_proc_link and not need_bb_rewrite:
        return ckpt, None

    tmp_dir = Path(tempfile.mkdtemp(prefix="val_loss_ckpt_"))
    for p in ckpt.iterdir():
        if p.name == "config.json" and need_bb_rewrite:
            continue
        os.symlink(p, tmp_dir / p.name)
    for fn in proc_files:
        dst = tmp_dir / fn
        src = ckpt.parent / "processor" / fn
        if not dst.exists() and src.is_file():
            os.symlink(src, dst)
    if need_bb_rewrite and cfg_data:
        cfg_data["model_name"] = backbone_override
        (tmp_dir / "config.json").write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
    return tmp_dir, tmp_dir


def _group_layout(processor, tag: str) -> list[tuple[str, int, int]]:
    cfg = processor.modality_configs[tag]["action"]
    sa = getattr(processor, "state_action_processor", None)
    if sa is None:
        raise AttributeError("processor missing state_action_processor")
    params = sa.norm_params[tag]["action"]
    out: list[tuple[str, int, int]] = []
    cur = 0
    for key in cfg.modality_keys:
        p = params[key]
        first = next(iter(p.values())) if isinstance(p, dict) else p
        d = len(first)
        out.append((key, cur, d))
        cur += d
    return out


def _ensure_video_decoder() -> None:
    """Fallback to OpenCV VideoCapture when torchcodec native libs cannot load."""
    from gr00t.utils import video_utils

    try:
        video_utils._get_video_decoder_cls()
        return
    except Exception as exc:
        log.warning("torchcodec unavailable (%s); falling back to cv2.VideoCapture", exc)

    import cv2

    def _cv2_frames_by_indices(video_path, indices, decoder_kwargs=None):
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.size == 0:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        max_idx = int(idx_arr.max())
        frames: list[np.ndarray] = []
        try:
            for fi in range(max_idx + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if len(frames) <= max_idx:
            raise IndexError(
                f"Requested frame {max_idx} from {video_path} with only {len(frames)} frames"
            )
        if np.array_equal(idx_arr, np.arange(len(frames), dtype=np.int64)):
            return np.stack(frames, axis=0)
        return np.stack([frames[int(i)] for i in idx_arr], axis=0)

    def _cv2_all_frames(video_path, decoder_kwargs=None):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        pts = np.arange(len(frames), dtype=np.float64) / fps
        return np.stack(frames, axis=0), pts

    def _cv2_frames_by_timestamps(video_path, timestamps, decoder_kwargs=None):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        idx = np.round(np.asarray(timestamps, dtype=np.float64) * fps).astype(np.int64)
        return _cv2_frames_by_indices(video_path, idx, decoder_kwargs)

    video_utils.get_frames_by_indices = _cv2_frames_by_indices
    video_utils.get_all_frames = _cv2_all_frames
    video_utils.get_frames_by_timestamps = _cv2_frames_by_timestamps
    lep_mod = sys.modules.get("gr00t.data.dataset.lerobot_episode_loader")
    if lep_mod is not None:
        lep_mod.get_frames_by_indices = _cv2_frames_by_indices


def run_split(
    model,
    processor,
    ds_path: Path,
    *,
    tag: str,
    batches: int,
    batch_size: int,
    shard_size: int,
    sampling: float,
    allow_padding: bool,
    seed: int,
    device: str,
) -> dict:
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    _ensure_video_decoder()
    from gr00t.data.embodiment_tags import EmbodimentTag

    emb = EmbodimentTag.resolve(tag)
    single = ShardedSingleStepDataset(
        dataset_path=str(ds_path),
        embodiment_tag=emb,
        modality_configs=processor.modality_configs[tag],
        shard_size=shard_size,
        episode_sampling_rate=sampling,
        seed=seed,
        allow_padding=allow_padding,
    )
    mix = ShardedMixtureDataset(
        datasets=[single],
        weights=[1.0],
        processor=processor,
        seed=seed,
        training=False,
        num_shards_per_epoch=1,
        override_pretraining_statistics=False,
    )
    schedule = mix.filter_shard_sample_schedule()
    available = sum(single.get_shard_length(s) for _, s in schedule)
    n_batches = min(batches, max(1, available // batch_size))
    loader = torch.utils.data.DataLoader(
        mix, batch_size=batch_size, num_workers=0, collate_fn=processor.collator
    )
    se_sum = cnt_sum = a_sum = a_sq = a_cnt = sat_cnt = None
    se_all = mask_all = None
    reported: list[float] = []
    done = 0
    t0 = time.time()

    with torch.no_grad():
        for bi, raw_batch in enumerate(loader):
            if bi >= n_batches:
                break
            inner = raw_batch["inputs"]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(inner)
            se = out["action_loss"].float()
            mask = out["action_mask"].float()
            act = inner["action"].to(device=mask.device, dtype=torch.float32)

            if se_sum is None:
                h, d = se.shape[1], se.shape[2]
                se_all = torch.zeros(n_batches * batch_size, h, d, dtype=torch.float32)
                mask_all = torch.zeros(n_batches * batch_size, h, d, dtype=torch.bool)
                se_sum = torch.zeros(h, d, dtype=torch.float64)
                cnt_sum = torch.zeros(h, d, dtype=torch.float64)
                a_sum = torch.zeros(h, d, dtype=torch.float64)
                a_sq = torch.zeros(h, d, dtype=torch.float64)
                a_cnt = torch.zeros(h, d, dtype=torch.float64)
                sat_cnt = torch.zeros(h, d, dtype=torch.float64)

            se_sum += se.sum(0).double().cpu()
            cnt_sum += mask.sum(0).double().cpu()
            m = mask.double()
            a_sum += (act * m).sum(0).double().cpu()
            a_sq += (act * act * m).sum(0).double().cpu()
            a_cnt += m.sum(0).cpu()
            sat_cnt += (((act.abs() >= 0.999).double()) * m).sum(0).cpu()
            se_all[done : done + se.shape[0]] = se.cpu()
            mask_all[done : done + se.shape[0]] = mask.bool().cpu()
            reported.append(float(out["loss"]))
            done += se.shape[0]
            if (bi + 1) % 16 == 0 or bi == n_batches - 1:
                log.info(
                    "  batch %d/%d  val_loss=%.5f  (%.1f samples/s)",
                    bi + 1,
                    n_batches,
                    float(np.mean(reported[-16:])),
                    done / max(1e-9, time.time() - t0),
                )

    _close = getattr(mix, "close", None)
    if callable(_close):
        _close()

    eps = 1e-12
    loss_map = (se_sum / cnt_sum.clamp_min(eps)).numpy()
    valid = cnt_sum.numpy() > 0
    mean_a = np.where(valid, a_sum.numpy() / a_cnt.clamp_min(eps).numpy(), 0.0)
    var_a = np.where(valid, a_sq.numpy() / a_cnt.clamp_min(eps).numpy() - mean_a**2, 0.0)
    sat = np.where(valid, sat_cnt.numpy() / a_cnt.clamp_min(eps).numpy(), 0.0)

    w = valid.astype(np.float64)
    per_dim_loss = (loss_map * w).sum(0) / np.maximum(w.sum(0), 1)
    per_dim_var = (var_a * w).sum(0) / np.maximum(w.sum(0), 1)
    per_dim_sat = (sat * w).sum(0) / np.maximum(w.sum(0), 1)
    total_se = float(se_sum.sum())
    dim_share = se_sum.sum(0).numpy() / max(total_se, eps)
    horizon_loss = (loss_map.sum(1) / np.maximum(w.sum(1), 1)).round(6).tolist()
    total_loss = total_se / float(cnt_sum.sum().clamp_min(eps))

    return {
        "dataset": str(ds_path),
        "n_samples": int(done),
        "n_batches": n_batches,
        "batch_size": batch_size,
        "total_loss": round(total_loss, 6),
        "reported_loss_mean": round(float(np.mean(reported)), 6),
        "horizon": int(loss_map.shape[0]),
        "dim_loss": per_dim_loss.round(6).tolist(),
        "dim_var": per_dim_var.round(6).tolist(),
        "dim_loss_over_var": (per_dim_loss / np.maximum(per_dim_var, eps)).round(3).tolist(),
        "dim_share": dim_share.round(6).tolist(),
        "dim_saturation": per_dim_sat.round(6).tolist(),
        "horizon_loss": horizon_loss,
        "horizon_tail_ratio_h39_h0": round(horizon_loss[-1] / max(horizon_loss[0], eps), 3) if horizon_loss else None,
        "loss_matrix": loss_map.round(6).tolist(),
        "seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    ap.add_argument("--val-dataset", required=True, help="Validation GR00T v2.1 dataset path")
    ap.add_argument("--train-dataset", default=None, help="Optional train split for train/val gap check")
    ap.add_argument("--modality-config-path", default=None, help="Path to galbot_config.py")
    ap.add_argument("--backbone-model-path", default=None, help="Optional Cosmos-Reason2-2B path override")
    ap.add_argument("--groot-repo", default=None, help="Path to gr00t package root (e.g. gr00t_4090_infra/src)")
    ap.add_argument("--batches", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--sampling", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="new_embodiment")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.groot_repo and os.path.isdir(args.groot_repo) and args.groot_repo not in sys.path:
        sys.path.insert(0, args.groot_repo)
    if args.modality_config_path:
        _load_modality_cfg(Path(args.modality_config_path))

    from gr00t.model.gr00t_n1d7 import gr00t_n1d7 as _model_mod  # noqa: F401
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from transformers import AutoModel

    ckpt = Path(args.checkpoint).resolve()
    load_dir, tmp_dir = _prepare_ckpt_dir(ckpt, args.backbone_model_path)
    try:
        processor = Gr00tN1d7Processor.from_pretrained(
            load_dir,
            transformers_loading_kwargs={"trust_remote_code": True, "local_files_only": True},
        )
        model = AutoModel.from_pretrained(
            load_dir,
            tune_llm=False,
            tune_visual=False,
            tune_projector=False,
            tune_diffusion_model=False,
            load_bf16=True,
            transformers_loading_kwargs={"trust_remote_code": True, "local_files_only": True},
            local_files_only=True,
        ).to(args.device).eval()

        layout = _group_layout(processor, args.tag)
        splits = [("val", Path(args.val_dataset))]
        if args.train_dataset:
            splits.append(("train", Path(args.train_dataset)))

        runs = {}
        for name, ds_p in splits:
            res = run_split(
                model,
                processor,
                ds_p,
                tag=args.tag,
                batches=args.batches,
                batch_size=args.batch_size,
                shard_size=args.shard_size,
                sampling=args.sampling,
                allow_padding=False,
                seed=args.seed,
                device=args.device,
            )
            groups = []
            for gname, s, d in layout:
                g_loss = float(np.mean(res["dim_loss"][s : s + d]))
                g_var = float(np.mean(res["dim_var"][s : s + d]))
                g_share = float(np.sum(res["dim_share"][s : s + d]))
                groups.append({
                    "name": gname,
                    "start": s,
                    "dim": d,
                    "loss": round(g_loss, 6),
                    "var": round(g_var, 6),
                    "loss_over_var": round(g_loss / max(g_var, 1e-12), 3),
                    "share_pct": round(100.0 * g_share, 2),
                })
            res["groups"] = groups
            runs[name] = res
            log.info(
                "== %s: total_loss=%.5f  h39/h0=%.2fx  (%d samples in %.1fs)",
                name,
                res["total_loss"],
                res["horizon_tail_ratio_h39_h0"] or 0.0,
                res["n_samples"],
                res["seconds"],
            )
            for g in groups:
                log.info(
                    "   %-11s [%2d:%2d] loss=%.5f  share=%5.1f%%  loss/Var=%.2f",
                    g["name"],
                    g["start"],
                    g["start"] + g["dim"],
                    g["loss"],
                    g["share_pct"],
                    g["loss_over_var"],
                )

        payload = {
            "checkpoint": str(ckpt),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "layout": [{"name": n, "start": s, "dim": d} for n, s, d in layout],
            "runs": runs,
        }
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log.info("WROTE %s", out)
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
