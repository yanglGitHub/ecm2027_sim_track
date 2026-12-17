"""Minimal policy used only to smoke-test the eval IPC pipeline."""
from typing import Any, Dict

import torch

from policy.base import BasePolicy


class SmokeZeroPolicy(BasePolicy):
    def get_model(self, usr_args: Dict[str, Any]) -> Any:
        self.model = "zero"
        return self.model

    def get_action(self) -> Any:
        return None

    def reset_model(self) -> None:
        pass

    def eval(self, task_env: Any, observation: Dict[str, Any],
             usr_args: Dict[str, Any], video_writer: Any) -> bool:
        dim = int(usr_args.get("actions_dim", 20))
        num_envs = int(usr_args.get("env_cfg", {}).get("num_envs", 1))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        action = torch.zeros(num_envs, dim, device=device, dtype=torch.float32)
        for _ in range(int(usr_args.get("max_steps", 5))):
            _, terminated, extras = self.step_environment(task_env, action, usr_args)
            if bool(torch.any(terminated.reshape(-1))):
                break
        return False
