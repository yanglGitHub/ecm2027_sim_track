"""Closed-loop evaluation of the ECM2027 *stage-2* subtask (extract the old part).

Why this exists
---------------
``ChamberServiceTask._check_success`` scores a six-stage sequence gate::

    stage_1 = lid lifted & held  ->  stage_2 = part lifted (gated by stage_1)
    ...  success = all(six stages)

A policy fine-tuned on the *stage-2 clip* never sees the lid being opened: the
training clips start at ``start_mode = cmd_close`` (gripper already closing on the
part, lid already open). Running such a policy through the six-stage evaluator can
only ever produce ``stage_1 == False``, so stage 2 is never awarded and the score
is structurally 0 -- that says nothing about the policy.

This entrypoint evaluates the subtask the policy was actually trained for:

  1. build the env through the project's own factory (same path as env_server);
  2. reset, then force the chamber lid open (the clip's initial condition);
  3. let the fine-tuned policy act for a fixed horizon;
  4. award only the stage-2/3 criteria:
       P2  ``2_part_lifted_1cm``     -- old part raised >= PART_LIFT_HEIGHT_M
       P3  ``3_part_in_box_stable``  -- old part inside the box and at rest

It imports the upstream constants and helpers from ``ChamberServiceTask`` so the
thresholds stay identical to the official scorer, and does not modify that class
or its six-stage gate.

Usage::

    python -m robofinals.applications.eval.entrypoints.stage2_eval \
        --config configs/evaluation/chamber_stage2_eval.yml --headless
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Isaac Sim must be launched before anything that touches omni.
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
# Source-tree IsaacLab 3+ stores runtime quats in (x, y, z, w); prevent wxyz misdetection.
os.environ.setdefault("LW_SIM_QUAT_LAYOUT", "xyzw")
_REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "policy"), str(_REPO_ROOT / "vendor" / "isaaclab_arena")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def _prepare_windows_isaac_env() -> None:
    """Apply Windows native Isaac Sim precautions (PATH sanitize, D: caches, _cache.json)."""
    if os.name != "nt":
        return
    kept = []
    for p in os.environ.get("PATH", "").split(os.pathsep):
        try:
            if p and (not os.path.isdir(p) or os.listdir(p) is not None):
                kept.append(p)
        except OSError:
            pass
    os.environ["PATH"] = os.pathsep.join(kept)

    fabpm_root = Path(__file__).resolve().parents[5]
    if (fabpm_root / "caches").is_dir() or str(fabpm_root).lower().endswith("fabpm"):
        for sub in ("warp", "omni", "xdg", "ov", "home", "optix"):
            (fabpm_root / "caches" / sub).mkdir(parents=True, exist_ok=True)
        (fabpm_root / "piptmp").mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WARP_CACHE_PATH", str(fabpm_root / "caches" / "warp"))
        os.environ.setdefault("OPTIX_CACHE_PATH", str(fabpm_root / "caches" / "optix"))
        os.environ.setdefault("TMP", str(fabpm_root / "piptmp"))
        os.environ.setdefault("TEMP", str(fabpm_root / "piptmp"))

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        try:
            tex_dir = Path(local_appdata) / "ov" / "cache" / "texturecache"
            tex_dir.mkdir(parents=True, exist_ok=True)
            cache_file = tex_dir / "_cache.json"
            if not cache_file.exists():
                cache_file.write_text("{}", encoding="utf-8")
        except OSError:
            pass


def _expand(value):
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def parse_args():
    p = argparse.ArgumentParser(description="Stage-2 closed-loop evaluation")
    p.add_argument("--config", required=True, help="Stage-2 evaluation YAML")
    p.add_argument("--checkpoint", default=None, help="Override policy checkpoint path")
    p.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--enable_cameras",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override env_cfg.enable_cameras (defaults to config value, or True)",
    )
    p.add_argument("--device", default=None, help="Policy inference device (e.g. cuda:0)")
    p.add_argument("--out-json", default="./eval_result/stage2_eval.json")
    p.add_argument("--max-steps", type=int, default=0, help="Override horizon")
    p.add_argument("--episodes", type=int, default=0, help="Override test_num")
    p.add_argument("--record-video", action="store_true", default=False)
    p.add_argument("--video-dir", default=None, help="Directory for 3-view rollout MP4s")
    p.add_argument("--video-stride", type=int, default=2, help="Capture every Nth step for MP4 video (default 2)")
    p.add_argument("--num-envs", type=int, default=0, help="Override env_cfg.num_envs (default 1)")
    p.add_argument("--execution-horizon", type=int, default=0, help="Override policy execution_horizon (e.g. 8 or 16)")
    p.add_argument("--gripper-close-threshold", type=float, default=-1.0, help="Override gripper_close_threshold (>=0)")
    p.add_argument(
        "--compile-policy",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile on VLM backbone and DiT action head (default False)",
    )
    p.add_argument(
        "--dump-stills",
        action="store_true",
        default=False,
        help="Also save native-resolution PNG stills (head 640x480, wrists 224x224) at key steps",
    )
    p.add_argument(
        "--stills-every",
        type=int,
        default=100,
        help="Save a native-resolution still every N control steps (default 100)",
    )
    return p.parse_args()


def _to_np_vec3(pos: Any) -> np.ndarray:
    arr = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
    return np.asarray(arr, dtype=np.float64).reshape(-1, 3)[0]


def _to_np_vec3_batch(pos: Any, num_envs: int) -> np.ndarray:
    arr = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
    return np.asarray(arr, dtype=np.float64).reshape(num_envs, 3)


def _split_views(obs: dict[str, Any], env_idx: int = 0) -> dict[str, np.ndarray]:
    """Return the three camera views at their **native** resolution for env_idx."""
    from policy.stage2_gr00t_policy import CAMERA_CANDIDATES, Stage2Gr00tPolicy

    merged = Stage2Gr00tPolicy._merge_obs(obs) if isinstance(obs, dict) else {}
    out: dict[str, np.ndarray] = {}
    for cam_key in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
        val = None
        for cand in CAMERA_CANDIDATES[cam_key]:
            if cand in merged and merged[cand] is not None:
                val = merged[cand]
                break
        if val is None:
            continue
        arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
        if arr.ndim == 4:
            arr = arr[env_idx] if arr.shape[0] > env_idx else arr[0]
        if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
        out[cam_key] = np.ascontiguousarray(arr)
    return out


def _extract_rgb_views(obs: dict[str, Any], target_h: int = 224, env_idx: int = 0) -> np.ndarray | None:
    """Build one target_h x (sum of aspect-kept widths) x 3 uint8 frame for env_idx."""
    views = _split_views(obs, env_idx=env_idx)
    if len(views) < 3:
        return None
    import cv2

    resized = []
    for cam_key in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
        im = views[cam_key]
        h, w = im.shape[:2]
        if h != target_h:
            new_w = max(1, int(round(w * target_h / h)))
            interp = cv2.INTER_AREA if h > target_h else cv2.INTER_CUBIC
            im = cv2.resize(im, (new_w, target_h), interpolation=interp)
        resized.append(im)
    return np.concatenate(resized, axis=1)


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 25.0) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps)
    except Exception:
        import cv2

        h, w, _ = frames[0].shape
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for frame in frames:
            writer.write(frame[:, :, ::-1])
        writer.release()


class Stage2Scorer:
    """Awards only the stage-2 (lift) and stage-3 (in box, held still) criteria.

    Maintains its own ``_old_part_ref``, ``_prev_pos``, and ``_in_box_hold_s``
    so it is decoupled from ``ChamberServiceTask._check_success`` (which overwrites
    ``task._prev_old_pos`` during ``env.step()`` and gates stage 2 on stage 1).
    """

    def __init__(self, task, env, step_dt: float | None = None):
        self.task = task
        self.env = env
        self.num_envs = int(getattr(env, "num_envs", 1))
        unwrapped = getattr(env, "unwrapped", env)
        inferred_dt = float(getattr(task, "_step_dt", 0.0) or getattr(unwrapped, "step_dt", 0.0) or 0.02)
        self.step_dt = float(step_dt if step_dt is not None else inferred_dt)
        self.lift_height_m = float(getattr(task, "PART_LIFT_HEIGHT_M", 0.01))
        self.stable_lin_vel = float(getattr(task, "STABLE_LIN_VEL", 0.05))
        self.stable_duration_s = float(getattr(task, "STABLE_DURATION_S", 1.0))
        self.reset()

    def reset(self) -> None:
        n = self.num_envs
        self._old_part_ref: np.ndarray | None = None
        self._prev_pos: np.ndarray | None = None
        self._in_box_hold_s = np.zeros(n, dtype=np.float64)
        self._p2 = np.zeros(n, dtype=bool)
        self._p3_any = np.zeros(n, dtype=bool)
        self._p3_stable = np.zeros(n, dtype=bool)
        self._max_lift = np.zeros(n, dtype=np.float64)
        self._min_box_dist: list[float | None] = [None] * n
        self._final_box_dist: list[float | None] = [None] * n

    @property
    def p2_part_lifted(self) -> bool:
        return bool(self._p2[0])

    @property
    def p3_in_box_any(self) -> bool:
        return bool(self._p3_any[0])

    @property
    def p3_part_in_box_stable(self) -> bool:
        return bool(self._p3_stable[0])

    @property
    def max_lift_m(self) -> float:
        return float(self._max_lift[0])

    @property
    def min_box_dist_m(self) -> float | None:
        return self._min_box_dist[0]

    @property
    def final_box_dist_m(self) -> float | None:
        return self._final_box_dist[0]

    def latch_reference(self) -> None:
        old_pos_raw = self.task._asset_pos_w(self.env, "Chamber002")
        old_pos = _to_np_vec3_batch(old_pos_raw, self.num_envs)
        self._old_part_ref = old_pos.copy()
        self._prev_pos = old_pos.copy()
        self._in_box_hold_s.fill(0.0)

    def __call__(self) -> tuple[bool, bool] | None:
        old_pos_raw = self.task._asset_pos_w(self.env, "Chamber002")
        old_pos = _to_np_vec3_batch(old_pos_raw, self.num_envs)
        if self._old_part_ref is None:
            self.latch_reference()
            return None

        lift_m = old_pos[:, 2] - self._old_part_ref[:, 2]
        self._max_lift = np.maximum(self._max_lift, lift_m)
        lifted_now = lift_m >= self.lift_height_m
        self._p2 |= lifted_now

        in_box_raw = self.task._part_inside_box(self.env, old_pos_raw)
        in_box_arr = np.asarray(in_box_raw.detach().cpu().numpy() if hasattr(in_box_raw, "detach") else in_box_raw, dtype=bool).reshape(self.num_envs)
        self._p3_any |= in_box_arr

        if self._prev_pos is not None and self.step_dt > 0.0:
            speeds = np.linalg.norm(old_pos - self._prev_pos, axis=1) / self.step_dt
        else:
            speeds = np.zeros(self.num_envs, dtype=np.float64)
        still_arr = speeds <= self.stable_lin_vel

        for i in range(self.num_envs):
            if in_box_arr[i] and still_arr[i]:
                self._in_box_hold_s[i] += self.step_dt
            else:
                self._in_box_hold_s[i] = 0.0
            if in_box_arr[i] and still_arr[i] and self._in_box_hold_s[i] >= (self.stable_duration_s - 1e-9):
                self._p3_stable[i] = True
        self._prev_pos = old_pos.copy()

        if hasattr(self.task, "_box_geometry"):
            try:
                cx, cy, _half, _rim_z = self.task._box_geometry()
                center = np.array([float(cx), float(cy)], dtype=np.float64)
                for i in range(self.num_envs):
                    dist = float(np.linalg.norm(old_pos[i, :2] - center))
                    self._final_box_dist[i] = dist
                    self._min_box_dist[i] = dist if self._min_box_dist[i] is None else min(self._min_box_dist[i], dist)
            except Exception:
                pass

        return bool(lifted_now[0]), bool(self._p3_stable[0])


def main():
    _prepare_windows_isaac_env()
    args = parse_args()
    # Neutralise argv for the WHOLE run, not just around the env_server import.
    # `robofinals/applications/eval/entrypoints/policy.py` executes
    # `args_cli = parser.parse_args()` at MODULE level (line 102), and that module is
    # reached lazily from inside the rollout loop (`_extract_rgb_views` -> policy.*).
    # If argv still holds our --config/--out-json/..., that parse dies with
    # "unrecognized arguments". Keeping argv clean for the whole main() is the only
    # place we can fix this without touching vendor code.
    sys.argv = [sys.argv[0]]

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.checkpoint:
        cfg["checkpoint"] = args.checkpoint
    for key in ("checkpoint", "modality_config_path", "backbone_model_path", "gr00t_repo"):
        if key in cfg and cfg[key] is not None:
            cfg[key] = _expand(cfg[key])
    policy_device = args.device or str(cfg.get("device", "cuda:0"))
    cfg["device"] = policy_device
    cfg["compile_policy"] = bool(args.compile_policy)
    if args.execution_horizon > 0:
        cfg["execution_horizon"] = int(args.execution_horizon)
    if args.gripper_close_threshold >= 0.0:
        cfg["gripper_close_threshold"] = float(args.gripper_close_threshold)

    env_cfg = dict(cfg.get("env_cfg") or {})
    if args.num_envs > 0:
        env_cfg["num_envs"] = int(args.num_envs)
    num_envs = max(1, int(env_cfg.get("num_envs", 1)))
    env_cfg["num_envs"] = num_envs
    if "layout" in env_cfg:
        env_cfg["layout"] = _expand(env_cfg["layout"])

    enable_cameras = bool(
        env_cfg.get("enable_cameras", True) if args.enable_cameras is None else args.enable_cameras
    )
    env_cfg["enable_cameras"] = enable_cameras
    env_device = str(env_cfg.get("device", "cpu"))
    env_cfg["device"] = env_device

    horizon = args.max_steps or int(cfg.get("horizon", 700))
    episodes = args.episodes or int(cfg.get("test_num", 5))
    force_lid_open = bool(cfg.get("lid_open_at_reset", True))
    lid_settle_steps = int(cfg.get("lid_settle_steps", 25))
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.video_dir) if args.video_dir else (out_json.parent / "videos")
    stills_dir = out_json.parent / "stills"
    if args.dump_stills:
        stills_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage2_eval] checkpoint={cfg['checkpoint']}")
    print(
        f"[stage2_eval] horizon={horizon} episodes={episodes} force_lid_open={force_lid_open} "
        f"env_device={env_device} policy_device={policy_device} enable_cameras={enable_cameras}"
    )

    # ---- launch the app + build the env through the project's own factory ----
    # NOTE: env_server builds its config via make_env_cfg(), which registers the gym
    # task and compiles the scene. Hand-rolling a DotDict here yields cfg.scene=None
    # and ManagerBasedRLEnv then fails on cfg.scene.num_envs. Reuse the same path.
    import gymnasium as gym  # noqa: F401  (registers gym envs on import)
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(argparse.Namespace(
        headless=args.headless,
        enable_cameras=enable_cameras,
        device=env_device,
        livestream=-1,
        kit_args="",
        anti_aliasing=0,
    ))
    simulation_app = launcher.app

    from robofinals.core.compat import CompatibilityLayer

    CompatibilityLayer(backend=env_cfg.get("physics_backend")).enable()

    # env_server's helpers read a module-level ``args_cli``; provide the bits they use.
    # argv was already neutralised at the top of main() (see the comment there), so the
    # import-time parse in env_server/policy sees a clean argv.
    from robofinals.applications.eval.entrypoints import env_server as _es

    _es.args_cli = argparse.Namespace(
        headless=args.headless,
        enable_rtsp=False,
        eval_env_config=None,
        rtsp_camera_name=None,
        rtsp_width=None,
        rtsp_height=None,
        rtsp_base_port=None,
        rtsp_mount_prefix=None,
        rtsp_advertise_host=None,
        rtsp_max_streams=None,
        rtsp_bitrate=None,
        anim_recording_enabled=False,
    )
    _es.app_launcher = launcher

    from robofinals.distributed.restful import DotDict

    cfg_obj = DotDict(env_cfg)
    defaults = {
        "scene_backend": "local", "task_backend": "local", "device": env_device,
        "robot_scale": 1.0, "first_person_view": False, "disable_fabric": False,
        "num_envs": num_envs, "usd_simplify": False, "video": False, "for_rl": False,
        "variant": "Visual", "concatenate_terms": False, "distributed": False,
        "physics_backend": None, "seed": 42, "sources": None, "object_projects": None,
        "execute_mode": "eval", "replay_cfgs": {"add_camera_to_observation": True},
        "enable_full_local_scene": False, "enable_cameras": enable_cameras,
        "rl": None, "init_robot_base_pos": None, "init_robot_base_ori": None,
    }
    for k, v in defaults.items():
        cfg_obj.setdefault(k, v)

    from robofinals.core.runtime.isaac import lifecycle_env_from_config

    task_name, compiled_cfg = _es.make_env_cfg(cfg_obj)

    env = lifecycle_env_from_config(
        compiled_cfg,
        env_name=task_name,
        application="eval",
        task_name=cfg_obj["task"],
        robot_name=cfg_obj["robot"],
        scene_name=cfg_obj["layout"],
        execute_mode="EVAL",
    )
    print("[stage2_eval] env built")

    task = getattr(env, "task", None) or getattr(getattr(env, "unwrapped", None), "task", None)
    if task is None:
        for holder in (env, getattr(env, "unwrapped", None)):
            cand = getattr(getattr(getattr(holder, "cfg", None), "isaaclab_arena_env", None), "task", None)
            if cand is not None:
                task = cand
                print("[stage2_eval] task resolved via cfg.isaaclab_arena_env.task")
                break
    if task is None:
        # Fallback: inspect termination terms if arena_env reference is absent.
        for holder_name in ("unwrapped", ""):
            holder = getattr(env, holder_name) if holder_name else env
            if holder is None:
                continue
            tm = getattr(holder, "termination_manager", None)
            for term_name in list(getattr(tm, "active_terms", []) or []):
                if "success" in str(term_name).lower():
                    cand = tm.get_term(term_name)
                    cand_fn = getattr(cand, "func", cand)
                    cand_self = getattr(cand_fn, "__self__", cand_fn)
                    if cand_self is not None and hasattr(cand_self, "_asset_pos_w"):
                        task = cand_self
                        print(f"[stage2_eval] task resolved via termination term {term_name!r}")
                        break
            if task is not None:
                break
    if task is None:
        # Last resort: dump what we do have so the failure is diagnosable.
        u = getattr(env, "unwrapped", env)
        tm = getattr(u, "termination_manager", None)
        raise RuntimeError(
            "could not locate the ChamberServiceTask instance on the env; "
            f"env={type(env).__name__} unwrapped={type(u).__name__} "
            f"active_terms={list(getattr(tm, 'active_terms', []) or [])}"
        )
    scorer = Stage2Scorer(task, env)

    # ---- load the fine-tuned GR00T policy -----------------------------------
    import importlib

    module_name, _, class_name = str(cfg["policy_name"]).partition(":")
    try:
        policy_mod = importlib.import_module(module_name)
    except ModuleNotFoundError:
        if "." not in module_name:
            policy_mod = importlib.import_module(f"policy.{module_name}")
        else:
            raise
    policy_cls = getattr(policy_mod, class_name)
    policy = policy_cls(cfg)
    if hasattr(policy, "set_env"):
        policy.set_env(env)
    print("[stage2_eval] policy loaded")

    records = []
    import torch
    from concurrent.futures import ThreadPoolExecutor

    video_stride = max(1, int(args.video_stride))
    video_fps = 25.0 / video_stride
    video_executor = ThreadPoolExecutor(max_workers=1) if args.record_video else None
    video_futures = []

    for round_start in range(0, episodes, num_envs):
        active_n = min(num_envs, episodes - round_start)
        obs, _ = env.reset()
        scorer.reset()
        if hasattr(policy, "reset_model"):
            policy.reset_model()

        if force_lid_open and getattr(task, "chamber", None) is not None:
            task.chamber.set_joint_state(1.0, 1.0, env, task.chamber.lid_joint_names)
            unwrapped = getattr(env, "unwrapped", env)
            joint_abs = cfg.get("settle_joint_positions") or {}
            joint_rel = cfg.get("settle_joint_pos_rel") or {}
            if (joint_abs or joint_rel) and hasattr(unwrapped, "scene") and "robot" in unwrapped.scene.keys():
                robot = unwrapped.scene["robot"]
                names = list(robot.data.joint_names)
                joint_map = joint_rel if joint_rel else joint_abs
                ids = [names.index(k) for k in joint_map if k in names]
                if ids:
                    vals = [float(joint_map[names[i]]) for i in ids]
                    q_set = torch.tensor(vals, dtype=torch.float32, device=unwrapped.device).unsqueeze(0).expand(env.num_envs, -1)
                    if joint_rel:
                        q_set = robot.data.default_joint_pos[:, ids] + q_set
                    dq_zero = torch.zeros_like(q_set)
                    robot.write_joint_state_to_sim(q_set, dq_zero, joint_ids=ids)
                    robot.set_joint_position_target(q_set, joint_ids=ids)
            if hasattr(unwrapped, "scene"):
                unwrapped.scene.write_data_to_sim()
            if hasattr(unwrapped, "sim"):
                unwrapped.sim.forward()
            if hasattr(unwrapped, "scene"):
                unwrapped.scene.update(dt=0.0)
            if hasattr(unwrapped, "observation_manager"):
                obs = unwrapped.observation_manager.compute()
            l_target = cfg.get("settle_left_arm_pose")
            r_target = cfg.get("settle_right_arm_pose")
            if l_target is not None and r_target is not None:
                l_arr = np.asarray(l_target, dtype=np.float32).reshape(7)
                r_arr = np.asarray(r_target, dtype=np.float32).reshape(7)
                l_arr[3:7] /= max(float(np.linalg.norm(l_arr[3:7])), 1e-8)
                r_arr[3:7] /= max(float(np.linalg.norm(r_arr[3:7])), 1e-8)
                lift_z = float(cfg.get("settle_clear_z", 1.45))
                mid_steps = max(1, lid_settle_steps // 2)
                for s_idx in range(lid_settle_steps):
                    l_cur = l_arr.copy()
                    r_cur = r_arr.copy()
                    if s_idx < mid_steps:
                        l_cur[2] = max(l_cur[2], lift_z)
                        r_cur[2] = max(r_cur[2], lift_z)
                    vec19 = np.concatenate(
                        [l_cur, r_cur, np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)]
                    )
                    hold = torch.from_numpy(vec19).to(device=env.device, dtype=torch.float32).unsqueeze(0)
                    if env.num_envs > 1:
                        hold = hold.expand(env.num_envs, -1)
                    obs, _, _, _, _ = env.step(hold)
            else:
                for _ in range(lid_settle_steps):
                    if hasattr(policy, "compute_hold_action"):
                        hold = policy.compute_hold_action(obs)
                    else:
                        hold = torch.zeros(env.num_envs, env.action_space.shape[-1], device=env.device)
                    obs, _, _, _, _ = env.step(hold)

        scorer.latch_reference()
        lid_norm_inits: list[float | None] = [None] * active_n
        if hasattr(task, "_lid_state"):
            try:
                lid_norm_t, _ = task._lid_state(env)
                for i in range(active_n):
                    lid_norm_inits[i] = float(lid_norm_t[i])
            except Exception:
                pass

        video_frames_list: list[list[np.ndarray]] = [[] for _ in range(active_n)]
        if args.record_video:
            for i in range(active_n):
                first_frame = _extract_rgb_views(obs, env_idx=i)
                if first_frame is not None:
                    video_frames_list[i].append(first_frame)

        def _dump_stills(tag: str) -> None:
            """Save native-resolution PNGs (no resampling) for the three cameras."""
            if not args.dump_stills:
                return
            try:
                import cv2

                for i in range(active_n):
                    ep_id = round_start + i
                    views = _split_views(obs, env_idx=i)
                    for cam, img in views.items():
                        cv2.imwrite(
                            str(stills_dir / f"ep{ep_id:03d}_{tag}_{cam}.png"),
                            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        )
            except Exception as exc:  # never let stills break the rollout
                print(f"[stage2_eval] stills failed at {tag}: {exc}")

        if args.dump_stills:
            _dump_stills("s0000")

        done_mask = [False] * active_n
        steps_used = [0] * active_n
        for t in range(horizon):
            action = policy.get_action(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            scorer()
            step_num = t + 1
            for i in range(active_n):
                if not done_mask[i]:
                    steps_used[i] = step_num
                    if args.record_video and (step_num % video_stride == 0):
                        frame = _extract_rgb_views(obs, env_idx=i)
                        if frame is not None:
                            video_frames_list[i].append(frame)
                    term_i = bool(terminated[i]) if hasattr(terminated, "__len__") else bool(terminated)
                    trunc_i = bool(truncated[i]) if hasattr(truncated, "__len__") else bool(truncated)
                    if bool(scorer._p3_stable[i]) or term_i or trunc_i:
                        done_mask[i] = True
            if args.dump_stills and step_num % max(1, args.stills_every) == 0:
                _dump_stills(f"s{step_num:04d}")
            if all(done_mask):
                break

        if args.dump_stills:
            _dump_stills(f"s{max(steps_used):04d}_final")

        for i in range(active_n):
            ep_id = round_start + i
            if args.record_video and video_frames_list[i] and video_executor is not None:
                video_futures.append(
                    video_executor.submit(_write_mp4, video_dir / f"ep_{ep_id:03d}.mp4", video_frames_list[i], video_fps)
                )
            rec = {
                "episode": ep_id,
                "lid_norm_init": lid_norm_inits[i],
                "p2_part_lifted": bool(scorer._p2[i]),
                "p3_in_box_any": bool(scorer._p3_any[i]),
                "p3_part_in_box_stable": bool(scorer._p3_stable[i]),
                "max_lift_m": round(float(scorer._max_lift[i]), 4),
                "min_box_dist_m": round(scorer._min_box_dist[i], 4) if scorer._min_box_dist[i] is not None else None,
                "final_box_dist_m": round(scorer._final_box_dist[i], 4) if scorer._final_box_dist[i] is not None else None,
                "steps_used": steps_used[i],
            }
            records.append(rec)
            print(
                f"[stage2_eval] ep{ep_id}: lid={lid_norm_inits[i]} p2={rec['p2_part_lifted']} "
                f"p3_any={rec['p3_in_box_any']} p3={rec['p3_part_in_box_stable']} "
                f"max_lift={rec['max_lift_m']:.3f}m steps={rec['steps_used']}",
                flush=True,
            )

    if video_executor is not None:
        for fut in video_futures:
            fut.result()
        video_executor.shutdown(wait=True)

    n = max(1, len(records))
    summary = {
        "checkpoint": cfg["checkpoint"],
        "instruction": cfg.get("instruction"),
        "horizon": horizon,
        "episodes": len(records),
        "p2_lift_rate": sum(r["p2_part_lifted"] for r in records) / n,
        "p3_any_rate": sum(r["p3_in_box_any"] for r in records) / n,
        "p3_in_box_rate": sum(r["p3_part_in_box_stable"] for r in records) / n,
        "records": records,
        "note": ("Stage-2 subtask only. P2 = old part raised >= PART_LIFT_HEIGHT_M; "
                 "P3 = part inside box and held still >= STABLE_DURATION_S. NOT comparable to the official "
                 "six-stage 13-point score."),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage2_eval] WROTE {out_json}")
    print(f"[stage2_eval] p2_lift_rate={summary['p2_lift_rate']:.1%} "
          f"p3_any_rate={summary['p3_any_rate']:.1%} "
          f"p3_in_box_rate={summary['p3_in_box_rate']:.1%}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
