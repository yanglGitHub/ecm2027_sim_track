"""24-D action replay policy for verifying training data inside the stage-2 simulator.

Loads a converted GR00T LeRobot v2.1 episode parquet (24-D ``action`` column)
or a raw LeRobot v3.0 episode parquet (20-D ``action`` column, converted on the
fly via ``convert_raw_actions_20_to_24``) and drives ``stage2_eval`` using the
exact same ``resample_and_convert_chunk`` (24-D @ dataset_fps -> 19-D @ 50 Hz)
pipeline as ``Stage2Gr00tPolicy``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from policy.base import BasePolicy
from policy.stage2_gr00t_policy import Stage2Gr00tPolicy, resample_and_convert_chunk


class Replay24DPolicy(BasePolicy):
    """Open-loop 24-D training-trajectory replay wrapped for ``stage2_eval``."""

    def __init__(self, usr_args: dict[str, Any]):
        self.dataset_fps = float(usr_args.get("dataset_fps", 30.0))
        self.control_freq_hz = float(usr_args.get("control_freq_hz", 50.0))
        self.gripper_close_threshold = float(usr_args.get("gripper_close_threshold", 0.85))
        self.action_device = str(usr_args.get("action_device", "cpu"))
        self.start_frame = int(usr_args.get("replay_start_frame", 0))
        self.parquet_path = Path(str(usr_args["replay_parquet"]))
        self._env: Any = None
        self._chunk19: np.ndarray | None = None
        self._step_idx = 0
        self._state_helper: Stage2Gr00tPolicy | None = None
        super().__init__(usr_args)

    def get_model(self, usr_args: dict[str, Any]) -> Any:
        if not self.parquet_path.is_file():
            raise FileNotFoundError(f"replay_parquet not found: {self.parquet_path}")
        tbl = pq.read_table(self.parquet_path, columns=["action"])
        raw = np.stack(tbl["action"].to_pylist()).astype(np.float32)
        if raw.ndim != 2 or raw.shape[1] not in (20, 24):
            raise ValueError(f"Expected (T, 20) or (T, 24) action array, got {raw.shape}")

        if raw.shape[1] == 20:
            from scipy.spatial.transform import Rotation

            r_l = Rotation.from_quat(raw[:, 3:7].astype(np.float64)).as_matrix().astype(np.float32)
            r_r = Rotation.from_quat(raw[:, 10:14].astype(np.float64)).as_matrix().astype(np.float32)
            l_grip = np.where(raw[:, 14:15] < 0.0, 1.703, 0.0).astype(np.float32)
            r_grip = np.where(raw[:, 15:16] < 0.0, 1.703, 0.0).astype(np.float32)
            chunk24 = np.concatenate(
                [
                    raw[:, 0:3],
                    r_l[:, 0, :],
                    r_l[:, 1, :],
                    raw[:, 7:10],
                    r_r[:, 0, :],
                    r_r[:, 1, :],
                    l_grip,
                    r_grip,
                    raw[:, 16:20],
                ],
                axis=1,
            ).astype(np.float32)
        else:
            chunk24 = raw

        if self.start_frame > 0:
            chunk24 = chunk24[self.start_frame :]
        if len(chunk24) == 0:
            raise ValueError(f"Empty trajectory after start_frame={self.start_frame}")

        self.chunk24 = chunk24
        self._chunk19 = resample_and_convert_chunk(
            chunk24=chunk24,
            exec_horizon_30hz=len(chunk24),
            dataset_fps=self.dataset_fps,
            control_freq_hz=self.control_freq_hz,
            gripper_close_threshold=self.gripper_close_threshold,
        )
        return self.chunk24

    def set_env(self, env: Any) -> None:
        self._env = env
        unwrapped = getattr(env, "unwrapped", env)
        step_dt = float(getattr(unwrapped, "step_dt", 0.0))
        if step_dt > 0.0 and "control_freq_hz" not in self.usr_args:
            self.control_freq_hz = 1.0 / step_dt
            self._chunk19 = resample_and_convert_chunk(
                chunk24=self.chunk24,
                exec_horizon_30hz=len(self.chunk24),
                dataset_fps=self.dataset_fps,
                control_freq_hz=self.control_freq_hz,
                gripper_close_threshold=self.gripper_close_threshold,
            )
        if "action_device" not in self.usr_args and hasattr(unwrapped, "device"):
            self.action_device = str(unwrapped.device)

    def reset_model(self) -> None:
        self._step_idx = 0

    def get_action(self, observation: dict[str, Any] | None = None) -> torch.Tensor:
        assert self._chunk19 is not None
        idx = min(self._step_idx, len(self._chunk19) - 1)
        self._step_idx += 1
        n_envs = int(getattr(self._env, "num_envs", 1)) if self._env is not None else 1
        act = np.broadcast_to(self._chunk19[idx : idx + 1], (n_envs, 19)).copy()
        return torch.from_numpy(act).to(device=self.action_device, dtype=torch.float32)

    def compute_hold_action(self, observation: dict[str, Any]) -> torch.Tensor:
        if self._state_helper is None:
            helper = object.__new__(Stage2Gr00tPolicy)
            helper._env = self._env
            helper.action_device = self.action_device
            self._state_helper = helper
        return self._state_helper.compute_hold_action(observation)

    def eval(self, task_env, observation, usr_args, video_writer) -> bool:
        raise NotImplementedError("use stage2_eval entrypoint")
