"""GR00T N1.7 policy adapter for the stage-2 closed-loop evaluation.

Wraps ``Gr00tPolicy`` from the Isaac-GR00T checkout and maps the Isaac Lab
observation dict onto the 20-D state / 3-camera / language input the fine-tuned
model expects.

Observation contract (must match how the dataset was built):

    state  (20)  = left_arm xyz+rot6d (9) | right_arm xyz+rot6d (9)
                   | left_hand (1) | right_hand (1)
    action (24)  = left_arm (9) | right_arm (9) | left_hand (1) | right_hand (1)
                   | wheels (4)
    video        = head / left wrist / right wrist RGB
    language     = "Pick up the white disk from the chamber and place it on the side table."
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
import torch

from policy.base import BasePolicy

# Isaac-GR00T is a separate checkout on the evaluation box.
_GR00T_ROOTS = [
    "/训练数据/gr00t_galbot/Isaac-GR00T-main",
]
for _root in _GR00T_ROOTS:
    if os.path.isdir(_root) and _root not in sys.path:
        sys.path.insert(0, _root)

# Camera key -> modality key used by galbot_config.py
CAMERA_MAP = {
    "head_camera": "first_person_camera",
    "left_wrist_camera": "left_hand_camera",
    "right_wrist_camera": "right_hand_camera",
}


class Stage2Gr00tPolicy(BasePolicy):
    """Fine-tuned GR00T policy for the stage-2 (extract old part) subtask."""

    def __init__(self, usr_args: dict[str, Any]):
        self.action_horizon = int(usr_args.get("action_horizon", 16))
        self.exec_horizon = int(usr_args.get("execution_horizon", 16))
        self._chunk: np.ndarray | None = None
        self._chunk_idx = 0
        super().__init__(usr_args)

    # ---------------- required overrides ----------------

    def get_model(self, usr_args: dict[str, Any]) -> Any:
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        ckpt = usr_args["checkpoint"]
        device = usr_args.get("device", "cuda:0")
        self.model = Gr00tPolicy(
            model_path=str(ckpt),
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            device=device,
            strict=True,
        )
        self.modality = self.model.get_modality_config()
        return self.model

    def get_action(self, observation: dict[str, Any] | None = None) -> np.ndarray:
        """Return one 24-D action for the current step (re-plans every exec_horizon)."""
        if self._chunk is None or self._chunk_idx >= self.exec_horizon:
            self._chunk = self._infer_chunk(observation)
            self._chunk_idx = 0
        action = self._chunk[self._chunk_idx]
        self._chunk_idx += 1
        return np.asarray(action, dtype=np.float32)

    def eval(self, task_env, observation, usr_args, video_writer) -> bool:
        raise NotImplementedError("use the stage2_eval entrypoint, not the six-stage one")

    def reset_model(self) -> None:
        self._chunk = None
        self._chunk_idx = 0

    # ---------------- internals ----------------

    def _infer_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        """Build the GR00T observation and run one forward pass."""
        from gr00t.data.utils import parse_observation_gr00t

        obs = self._encode(observation)
        parsed = parse_observation_gr00t(obs, self.modality)
        action_dict, _ = self.model.get_action(parsed)

        # Concatenate the per-modality action slices in the same order the
        # dataset used: left_arm, right_arm, left_hand, right_hand, wheels.
        order = ["left_arm", "right_arm", "left_hand", "right_hand", "wheels"]
        horizon = None
        parts = []
        for key in order:
            arr = np.atleast_2d(np.asarray(action_dict[key][0], dtype=np.float32))
            if arr.ndim == 1:
                arr = arr[:, None]
            parts.append(arr)
            horizon = arr.shape[0] if horizon is None else min(horizon, arr.shape[0])
        chunk = np.concatenate([p[:horizon] for p in parts], axis=-1)
        return chunk

    def _encode(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Map an Isaac Lab obs dict onto the GR00T ``state.*`` / ``video.*`` keys."""
        merged: dict[str, Any] = {}
        for group in ("policy", "embodiment_general_obs"):
            src = observation.get(group)
            if isinstance(src, dict):
                merged.update(src)

        def take(name_hint: str) -> np.ndarray | None:
            for key, val in merged.items():
                if name_hint in key.lower():
                    arr = val.detach().cpu().numpy() if torch.is_tensor(val) else np.asarray(val)
                    return arr
            return None

        out: dict[str, Any] = {}

        # --- proprioceptive state (20 D) ---
        state = take("state")
        if state is None:
            raise KeyError(f"no state-like key in observation: {list(merged)}")
        state = np.asarray(state).reshape(-1)[:20]
        out["state.left_arm"] = state[0:9]
        out["state.right_arm"] = state[9:18]
        out["state.left_hand"] = state[18:19]
        out["state.right_hand"] = state[19:20]

        # --- three camera views ---
        for cam_key, modality_key in CAMERA_MAP.items():
            img = take(modality_key) if take(modality_key) is not None else take(cam_key)
            if img is None:
                raise KeyError(f"missing camera {cam_key} (modality {modality_key})")
            img = np.asarray(img)
            if img.ndim == 4:
                img = img[0]
            if img.shape[0] == 3 and img.shape[-1] != 3:   # CHW -> HWC
                img = np.transpose(img, (1, 2, 0))
            out[f"video.{modality_key}"] = img

        # --- language ---
        for lang_key in self.modality["language"].modality_keys:
            out[lang_key] = self.instruction
        return out
