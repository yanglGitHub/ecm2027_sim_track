"""GR00T N1.7 policy adapter for the stage-2 closed-loop evaluation.

Wraps ``Gr00tPolicy`` from Isaac-GR00T and bridges the Isaac Lab Galbot-Mobile
observation/action contracts to the fine-tuned 20-D state / 24-D action model:

Training observation contract (from ``merged_v30_to_v21.py`` where ``state[t] = action[t-1, :20]``):
    state (20)   = left_arm_tcp_in_root (xyz + row0 + row1, 9)
                 | right_arm_tcp_in_root (xyz + row0 + row1, 9)
                 | left_gripper_pos (1) | right_gripper_pos (1)
                   where R_tcp_root = R_root^T @ R_eef_w (ee_frame/DiffIK convention, no RX180)
    video        = head_camera, left_wrist_camera, right_wrist_camera (uint8, (1,1,H,W,3))
    language     = task instruction string

Training action contract (30 Hz):
    action (24)  = left_arm (9: xyz + row0 + row1 in root frame)
                 | right_arm (9: xyz + row0 + row1 in root frame)
                 | left_hand (1: 0=open, 1.703=close)
                 | right_hand (1: 0=open, 1.703=close)
                 | wheels (4: [w1, w2, w3, w4])

Simulator action contract (``Galbot-Mobile`` at env step_dt, typically 50 Hz):
    action (19)  = left_arm_action (7: root xyz + quat xyzw)
                 | right_arm_action (7: root xyz + quat xyzw)
                 | left_hand_action (1: BinaryJointPositionAction, <0 close / >=0 open)
                 | right_hand_action (1: BinaryJointPositionAction, <0 close / >=0 open)
                 | base_velocity_action (3: [vx, vy, wz] in body frame)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

# Source-tree IsaacLab 3+ stores runtime quats in (x, y, z, w); prevent wxyz misdetection.
os.environ.setdefault("LW_SIM_QUAT_LAYOUT", "xyzw")

from policy.base import BasePolicy
from robofinals.utils.isaac_data_compat import as_torch, sim_quat_raw_to_xyzw_np

# GR00T modality key -> candidate Isaac Lab obs keys (in priority order)
CAMERA_CANDIDATES: dict[str, tuple[str, ...]] = {
    "head_camera": ("first_person_camera", "first_person_camera_rgb", "head_camera"),
    "left_wrist_camera": ("left_hand_camera", "left_hand_camera_rgb", "left_wrist_camera"),
    "right_wrist_camera": ("right_hand_camera", "right_hand_camera_rgb", "right_wrist_camera"),
}


def _resolve_groot_roots(usr_args: dict[str, Any]) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    workspace_root = repo_root.parent
    candidates = [
        usr_args.get("gr00t_repo"),
        os.environ.get("GROOT_REPO"),
        "/训练数据/gr00t_galbot/Isaac-GR00T-main",
        str(workspace_root / "_gr00t_src" / "repo" / "Isaac-GR00T-main"),
        r"D:\model\fabPM\_gr00t_src\repo\Isaac-GR00T-main",
    ]
    for cand in candidates:
        if cand and os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)


def rot6d_rows_to_quat_xyzw(rot6d: np.ndarray) -> np.ndarray:
    """Invert ``gr00t_convert_galbot_to_v2`` (row0, row1) 6D rotation to ``xyzw`` quaternions."""
    arr = np.asarray(rot6d, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    r0 = arr[:, 0:3].copy()
    r1 = arr[:, 3:6].copy()
    r0 /= np.maximum(np.linalg.norm(r0, axis=-1, keepdims=True), 1e-8)
    r1 = r1 - np.sum(r0 * r1, axis=-1, keepdims=True) * r0
    r1 /= np.maximum(np.linalg.norm(r1, axis=-1, keepdims=True), 1e-8)
    r2 = np.cross(r0, r1)
    mats = np.stack([r0, r1, r2], axis=1)  # rows = r0, r1, r2
    quats = Rotation.from_matrix(mats).as_quat().astype(np.float32)
    return quats[0] if single else quats


def wheels4_to_body_vel3(wheels: np.ndarray) -> np.ndarray:
    """Map 4 omni-wheel speeds ``[w1, w2, w3, w4]`` -> ``[vx, vy, wz]``."""
    w1, w2, w3, w4 = wheels[..., 0], wheels[..., 1], wheels[..., 2], wheels[..., 3]
    vx = (w1 + w2 + w3 + w4) / 4.0
    vy = (-w1 + w2 + w3 - w4) / 4.0
    wz = (-w1 + w2 - w3 + w4) / 4.0
    return np.stack([vx, vy, wz], axis=-1).astype(np.float32)


def resample_and_convert_chunk(
    chunk24: np.ndarray,
    exec_horizon_30hz: int,
    dataset_fps: float,
    control_freq_hz: float,
    gripper_close_threshold: float = 0.85,
) -> np.ndarray:
    """Convert a (T_model, 24) 30 Hz GR00T chunk into (N_sim, 19) simulator actions."""
    t_model = int(chunk24.shape[0])
    exec_30 = max(1, min(int(exec_horizon_30hz), t_model))

    l_xyz = chunk24[:, 0:3].astype(np.float64)
    l_quat = rot6d_rows_to_quat_xyzw(chunk24[:, 3:9])
    r_xyz = chunk24[:, 9:12].astype(np.float64)
    r_quat = rot6d_rows_to_quat_xyzw(chunk24[:, 12:18])
    l_grip = chunk24[:, 18].astype(np.float64)
    r_grip = chunk24[:, 19].astype(np.float64)
    vel3 = wheels4_to_body_vel3(chunk24[:, 20:24]).astype(np.float64)

    if t_model > 1 and control_freq_hz > 0.0 and abs(control_freq_hz - dataset_fps) >= 0.5:
        n_sim = max(1, int(round(exec_30 * control_freq_hz / dataset_fps)))
        t_src = np.arange(t_model, dtype=np.float64)
        t_qry = np.clip(
            np.arange(n_sim, dtype=np.float64) * (dataset_fps / control_freq_hz),
            0.0,
            float(t_model - 1),
        )
        l_xyz_q = np.column_stack([np.interp(t_qry, t_src, l_xyz[:, d]) for d in range(3)])
        r_xyz_q = np.column_stack([np.interp(t_qry, t_src, r_xyz[:, d]) for d in range(3)])
        vel3_q = np.column_stack([np.interp(t_qry, t_src, vel3[:, d]) for d in range(3)])
        l_quat_q = Slerp(t_src, Rotation.from_quat(l_quat))(t_qry).as_quat()
        r_quat_q = Slerp(t_src, Rotation.from_quat(r_quat))(t_qry).as_quat()
        nearest = np.clip(np.round(t_qry).astype(int), 0, t_model - 1)
        l_grip_q = l_grip[nearest]
        r_grip_q = r_grip[nearest]
    else:
        l_xyz_q = l_xyz[:exec_30]
        r_xyz_q = r_xyz[:exec_30]
        vel3_q = vel3[:exec_30]
        l_quat_q = l_quat[:exec_30]
        r_quat_q = r_quat[:exec_30]
        l_grip_q = l_grip[:exec_30]
        r_grip_q = r_grip[:exec_30]

    # BinaryJointPositionAction: <0 closes gripper (1.703), >=0 opens gripper (0.0).
    l_cmd = np.where(l_grip_q > gripper_close_threshold, -1.0, 1.0)[:, None]
    r_cmd = np.where(r_grip_q > gripper_close_threshold, -1.0, 1.0)[:, None]

    return np.concatenate(
        [l_xyz_q, l_quat_q, r_xyz_q, r_quat_q, l_cmd, r_cmd, vel3_q],
        axis=1,
    ).astype(np.float32)


class Stage2Gr00tPolicy(BasePolicy):
    """Fine-tuned GR00T policy for the stage-2 (extract old part) subtask."""

    def __init__(self, usr_args: dict[str, Any]):
        self.exec_horizon_30hz = int(usr_args.get("execution_horizon", 16))
        self.dataset_fps = float(usr_args.get("dataset_fps", 30.0))
        self.control_freq_hz = float(usr_args.get("control_freq_hz", 50.0))
        self.gripper_close_threshold = float(usr_args.get("gripper_close_threshold", 0.85))
        self.quantize_gripper_state = bool(usr_args.get("quantize_gripper_state", False))
        self.state_source = str(usr_args.get("state_source", "obs")).strip().lower()
        if self.state_source not in ("obs", "last_cmd"):
            raise ValueError(f"Unsupported state_source={self.state_source!r}; expected 'obs' or 'last_cmd'")
        self.model_device = str(usr_args.get("device", "cuda:0"))
        self.action_device = str(usr_args.get("action_device", "cpu"))
        self.compile_policy = bool(usr_args.get("compile_policy", False))
        self._env: Any = None
        self._chunk19: np.ndarray | None = None  # shape (N, T_sim, 19)
        self._chunk_idx = 0
        self._last_cmd_state: np.ndarray | None = None  # shape (N, 20) when state_source == "last_cmd"
        self._action_layout_checked = False
        super().__init__(usr_args)

    def set_env(self, env: Any) -> None:
        """Bind the live Isaac Lab env for robot root_pose_w lookup and dt alignment."""
        self._env = env
        unwrapped = getattr(env, "unwrapped", env)
        step_dt = float(getattr(unwrapped, "step_dt", 0.0))
        if step_dt > 0.0 and "control_freq_hz" not in self.usr_args:
            self.control_freq_hz = 1.0 / step_dt
        if "action_device" not in self.usr_args and hasattr(unwrapped, "device"):
            self.action_device = str(unwrapped.device)

    # ---------------- required overrides ----------------

    def get_model(self, usr_args: dict[str, Any]) -> Any:
        _resolve_groot_roots(usr_args)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Register Galbot NEW_EMBODIMENT modality before loading if provided
        mod_cfg_path = usr_args.get("modality_config_path")
        if mod_cfg_path and os.path.isfile(str(mod_cfg_path)):
            import importlib.util

            spec = importlib.util.spec_from_file_location("galbot_config", str(mod_cfg_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        ckpt = Path(str(usr_args["checkpoint"]))
        cfg_file = ckpt / "config.json"
        if cfg_file.is_file():
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            bb_override = usr_args.get("backbone_model_path")
            model_name = cfg_data.get("model_name", "")
            if bb_override and os.path.isdir(str(bb_override)):
                pass
            elif model_name and not os.path.isdir(model_name):
                # Fallback to local workspace backbone when evaluating on Windows
                local_bb = Path(__file__).resolve().parents[2] / "checkpoints" / "nvidia" / "Cosmos-Reason2-2B"
                if local_bb.is_dir():
                    cfg_data["model_name"] = str(local_bb)
                    cfg_file.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")

        self.model = Gr00tPolicy(
            model_path=str(ckpt),
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            device=self.model_device,
            strict=True,
        )
        self.modality = self.model.get_modality_config()
        if self.compile_policy:
            self._try_compile_model()
        return self.model

    def _try_compile_model(self) -> None:
        """Compile DiT action head (and VLM backbone when flash_attention_2 is active)."""
        try:
            backbone = getattr(getattr(self.model, "model", None), "backbone", None)
            attn_impl = getattr(getattr(getattr(backbone, "model", None), "config", None), "_attn_implementation", None)
            if backbone is not None and attn_impl == "flash_attention_2":
                from gr00t.model.modules.qwen3_compile import compile_qwen3_vl

                compile_qwen3_vl(backbone, strategy="whole_submodules", mode="default")
                print("[stage2_eval] compiled VLM backbone (whole_submodules, default)", flush=True)
            else:
                print(f"[stage2_eval] VLM compile skipped (attn_impl={attn_impl})", flush=True)
        except Exception as exc:
            print(f"[stage2_eval] VLM compile skipped: {exc}", flush=True)
        try:
            dit = getattr(getattr(getattr(self.model, "model", None), "action_head", None), "model", None)
            if dit is not None:
                self.model.model.action_head.model = torch.compile(dit, mode="default", fullgraph=False)
                print("[stage2_eval] compiled DiT action head (default)", flush=True)
        except Exception as exc:
            print(f"[stage2_eval] DiT compile skipped: {exc}", flush=True)

    def get_action(self, observation: dict[str, Any] | None = None) -> torch.Tensor:
        """Return (N, 19) float32 tensor action for ``env.step()``."""
        if self._chunk19 is None or self._chunk_idx >= self._chunk19.shape[1]:
            self._chunk19 = self._infer_chunk19_batch(observation)
            self._chunk_idx = 0
        act = self._chunk19[:, self._chunk_idx, :]
        self._chunk_idx += 1
        self._record_last_cmd_state(act)
        return torch.from_numpy(act).to(device=self.action_device, dtype=torch.float32)

    @staticmethod
    def _act19_to_state20(act19: np.ndarray) -> np.ndarray:
        """Convert (N, 19) simulator command into (N, 20) GR00T state layout."""
        l_mat = Rotation.from_quat(act19[:, 3:7].astype(np.float64)).as_matrix().astype(np.float32)
        r_mat = Rotation.from_quat(act19[:, 10:14].astype(np.float64)).as_matrix().astype(np.float32)
        l_grip = np.where(act19[:, 14:15] < 0.0, 1.703, 0.0).astype(np.float32)
        r_grip = np.where(act19[:, 15:16] < 0.0, 1.703, 0.0).astype(np.float32)
        return np.concatenate(
            [
                act19[:, 0:3].astype(np.float32),
                l_mat[:, :2, :].reshape(-1, 6),
                act19[:, 7:10].astype(np.float32),
                r_mat[:, :2, :].reshape(-1, 6),
                l_grip,
                r_grip,
            ],
            axis=1,
        )

    def _record_last_cmd_state(self, act19: np.ndarray) -> None:
        if self.state_source == "last_cmd":
            self._last_cmd_state = self._act19_to_state20(act19)

    def compute_hold_action(self, observation: dict[str, Any]) -> torch.Tensor:
        """Build a (N, 19) hold-current-TCP action (grippers open, base still) for reset settle."""
        n_envs = self._infer_num_envs(observation)
        holds = []
        for idx in range(n_envs):
            root_pos, r_root, eef_pos, r_eef = self._extract_frames(observation, env_idx=idx)
            left_xyz = r_root.T @ (eef_pos[0] - root_pos)
            right_xyz = r_root.T @ (eef_pos[1] - root_pos)
            left_quat = Rotation.from_matrix(r_root.T @ r_eef[0]).as_quat().astype(np.float32)
            right_quat = Rotation.from_matrix(r_root.T @ r_eef[1]).as_quat().astype(np.float32)
            holds.append(
                np.concatenate(
                    [
                        left_xyz.astype(np.float32),
                        left_quat,
                        right_xyz.astype(np.float32),
                        right_quat,
                        np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    ]
                )
            )
        return torch.from_numpy(np.stack(holds, axis=0)).to(device=self.action_device, dtype=torch.float32)

    def eval(self, task_env, observation, usr_args, video_writer) -> bool:
        raise NotImplementedError("use the stage2_eval entrypoint, not the six-stage one")

    def reset_model(self) -> None:
        self._chunk19 = None
        self._chunk_idx = 0
        self._last_cmd_state = None

    # ---------------- internals ----------------

    def _check_action_layout(self) -> None:
        if self._action_layout_checked or self._env is None:
            return
        unwrapped = getattr(self._env, "unwrapped", self._env)
        am = getattr(unwrapped, "action_manager", None)
        if am is not None:
            terms = list(getattr(am, "active_terms", []) or [])
            total_dim = int(getattr(am, "total_action_dim", 0))
            expected = [
                "left_arm_action",
                "right_arm_action",
                "left_hand_action",
                "right_hand_action",
                "base_velocity_action",
            ]
            if terms != expected or total_dim != 19:
                raise RuntimeError(
                    f"Unexpected Galbot-Mobile action layout: terms={terms}, dim={total_dim}, "
                    f"expected={expected} (19-D)"
                )
        self._action_layout_checked = True

    def _infer_num_envs(self, observation: dict[str, Any]) -> int:
        if self._env is not None and hasattr(self._env, "num_envs"):
            return int(self._env.num_envs)
        merged = self._merge_obs(observation)
        if "eef_pos" in merged:
            val = merged["eef_pos"]
            return int(val.shape[0]) if hasattr(val, "shape") and len(val.shape) >= 2 else 1
        return 1

    def _infer_chunk19_batch(self, observation: dict[str, Any]) -> np.ndarray:
        """Build batched GR00T observation, run inference once for N envs, return (N, T_sim, 19)."""
        from gr00t.data.utils import parse_observation_gr00t

        self._check_action_layout()
        n_envs = self._infer_num_envs(observation)
        parsed_list = [
            parse_observation_gr00t(self._encode(observation, env_idx=i), self.modality)
            for i in range(n_envs)
        ]
        if n_envs == 1:
            batched = parsed_list[0]
        else:
            batched = {
                "video": {
                    k: np.concatenate([p["video"][k] for p in parsed_list], axis=0)
                    for k in parsed_list[0]["video"]
                },
                "state": {
                    k: np.concatenate([p["state"][k] for p in parsed_list], axis=0)
                    for k in parsed_list[0]["state"]
                },
                "language": {
                    k: [p["language"][k][0] for p in parsed_list]
                    for k in parsed_list[0]["language"]
                },
            }
        action_dict, _ = self.model.get_action(batched)

        order = ["left_arm", "right_arm", "left_hand", "right_hand", "wheels"]
        chunks = []
        for i in range(n_envs):
            parts = []
            t_min = None
            for key in order:
                arr = np.asarray(action_dict[key][i], dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[:, None]
                parts.append(arr)
                t_min = arr.shape[0] if t_min is None else min(t_min, arr.shape[0])
            chunk24 = np.concatenate([p[:t_min] for p in parts], axis=-1)
            chunks.append(
                resample_and_convert_chunk(
                    chunk24=chunk24,
                    exec_horizon_30hz=self.exec_horizon_30hz,
                    dataset_fps=self.dataset_fps,
                    control_freq_hz=self.control_freq_hz,
                    gripper_close_threshold=self.gripper_close_threshold,
                )
            )
        return np.stack(chunks, axis=0)

    @staticmethod
    def _merge_obs(observation: dict[str, Any]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        gen = observation.get("embodiment_general_obs")
        if isinstance(gen, dict):
            merged.update(gen)
        pol = observation.get("policy")
        if isinstance(pol, dict):
            merged.update(pol)
        return merged

    def _extract_frames(
        self, observation: dict[str, Any], env_idx: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return (root_pos_local, R_root_w, eef_pos_local[2,3], [R_eef_l, R_eef_r]) for env_idx."""
        merged = self._merge_obs(observation)

        def _np(val: Any) -> np.ndarray:
            return val.detach().cpu().numpy() if torch.is_tensor(val) else np.asarray(val)

        if "eef_pos" not in merged or "eef_quat" not in merged:
            raise KeyError(f"obs missing eef_pos/eef_quat; keys={sorted(merged.keys())}")

        eef_pos_all = _np(merged["eef_pos"])
        eef_pos_slice = (
            eef_pos_all[env_idx]
            if (eef_pos_all.ndim >= 3 or (eef_pos_all.ndim == 2 and eef_pos_all.shape[1] != 3)) and eef_pos_all.shape[0] > env_idx
            else eef_pos_all
        )
        eef_pos = eef_pos_slice.reshape(-1, 3)[:2].astype(np.float64)
        eef_quat_all = _np(merged["eef_quat"])
        eef_quat_slice = (
            eef_quat_all[env_idx]
            if (eef_quat_all.ndim >= 3 or (eef_quat_all.ndim == 2 and eef_quat_all.shape[1] != 4)) and eef_quat_all.shape[0] > env_idx
            else eef_quat_all
        )
        eef_quat_raw = eef_quat_slice.reshape(-1, 4)[:2]
        eef_quat_xyzw = sim_quat_raw_to_xyzw_np(eef_quat_raw).astype(np.float64)
        r_eef = [Rotation.from_quat(eef_quat_xyzw[i]).as_matrix() for i in range(2)]

        if "root_pose" in merged:
            rp_all = _np(merged["root_pose"])
            rp = (rp_all[env_idx] if rp_all.ndim >= 2 and rp_all.shape[0] > env_idx else rp_all).reshape(-1)[:7]
            root_pos = rp[:3].astype(np.float64)
            root_quat_xyzw = sim_quat_raw_to_xyzw_np(rp[3:7]).astype(np.float64)
        elif self._env is not None:
            unwrapped = getattr(self._env, "unwrapped", self._env)
            robot = unwrapped.scene["robot"]
            rp_w = as_torch(robot.data.root_pose_w)[env_idx].detach().cpu().numpy()
            origin = unwrapped.scene.env_origins[env_idx].detach().cpu().numpy()
            root_pos = (rp_w[:3] - origin[:3]).astype(np.float64)
            root_quat_xyzw = sim_quat_raw_to_xyzw_np(rp_w[3:7]).astype(np.float64)
        else:
            raise RuntimeError("Stage2Gr00tPolicy requires set_env(env) to read robot root_pose_w")

        r_root = Rotation.from_quat(root_quat_xyzw).as_matrix()
        return root_pos, r_root, eef_pos, r_eef

    def _encode(self, observation: dict[str, Any], env_idx: int = 0) -> dict[str, Any]:
        """Map an Isaac Lab obs dict onto GR00T ``state.*`` / ``video.*`` keys (with T=1 dim)."""
        merged = self._merge_obs(observation)
        if self.state_source == "last_cmd" and self._last_cmd_state is not None and env_idx < self._last_cmd_state.shape[0]:
            prev = self._last_cmd_state[env_idx]
            out: dict[str, Any] = {
                "state.left_arm": prev[0:9][None, :],
                "state.right_arm": prev[9:18][None, :],
                "state.left_hand": prev[18:19][None, :],
                "state.right_hand": prev[19:20][None, :],
            }
        else:
            root_pos, r_root, eef_pos, r_eef = self._extract_frames(observation, env_idx=env_idx)

            left_xyz = (r_root.T @ (eef_pos[0] - root_pos)).astype(np.float32)
            right_xyz = (r_root.T @ (eef_pos[1] - root_pos)).astype(np.float32)
            r_left_tcp = (r_root.T @ r_eef[0]).astype(np.float32)
            r_right_tcp = (r_root.T @ r_eef[1]).astype(np.float32)

            if "gripper_pos" not in merged:
                raise KeyError(f"obs missing gripper_pos; keys={sorted(merged.keys())}")
            grip = (
                merged["gripper_pos"].detach().cpu().numpy()
                if torch.is_tensor(merged["gripper_pos"])
                else np.asarray(merged["gripper_pos"])
            )
            grip = (grip[env_idx] if grip.ndim >= 2 and grip.shape[0] > env_idx else grip).reshape(-1)[:2].astype(np.float32)
            if self.quantize_gripper_state:
                grip = np.where(grip > self.gripper_close_threshold, 1.703, 0.0).astype(np.float32)

            out = {
                "state.left_arm": np.concatenate([left_xyz, r_left_tcp[0], r_left_tcp[1]])[None, :],
                "state.right_arm": np.concatenate([right_xyz, r_right_tcp[0], r_right_tcp[1]])[None, :],
                "state.left_hand": grip[0:1][None, :],
                "state.right_hand": grip[1:2][None, :],
            }

        for cam_key, candidates in CAMERA_CANDIDATES.items():
            img_val = None
            for cand in candidates:
                if cand in merged and merged[cand] is not None:
                    img_val = merged[cand]
                    break
            if img_val is None:
                raise KeyError(f"missing camera {cam_key} (tried {candidates}); keys={sorted(merged.keys())}")
            img = img_val.detach().cpu().numpy() if torch.is_tensor(img_val) else np.asarray(img_val)
            if img.ndim == 4:
                img = img[env_idx] if img.shape[0] > env_idx else img[0]
            if img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
                img = np.transpose(img, (1, 2, 0))
            if img.shape[-1] == 4:
                img = img[..., :3]
            if img.dtype != np.uint8:
                img = np.clip(img * 255.0 if img.max() <= 1.5 else img, 0, 255).astype(np.uint8)
            out[f"video.{cam_key}"] = img[None, ...]  # (T=1, H, W, 3) uint8

        for lang_key in self.modality["language"].modality_keys:
            out[lang_key] = self.instruction
        return out
