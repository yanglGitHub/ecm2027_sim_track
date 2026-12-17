"""Diagnostic policy: dump observation keys/shapes, then return False."""
from typing import Any, Dict
import numpy as np, torch
from policy.base import BasePolicy

class DebugObsPolicy(BasePolicy):
    def get_model(self, usr_args): return "debug"
    def get_action(self): return None
    def reset_model(self): pass
    def eval(self, task_env, observation, usr_args, video_writer):
        def dump(prefix, d, depth=0):
            if not isinstance(d, dict):
                sh = getattr(d, "shape", None)
                print(f"{prefix}: {type(d).__name__} shape={sh}")
                return
            for k, v in d.items():
                if isinstance(v, dict):
                    print(f"{prefix}.{k}: dict keys={list(v.keys())}")
                    if depth < 2: dump(f"{prefix}.{k}", v, depth+1)
                else:
                    print(f"{prefix}.{k}: {type(v).__name__} shape={getattr(v,'shape',None)}")
        print("=== OBS TOP KEYS ===", list(observation.keys()))
        dump("obs", observation)
        dim = int(usr_args.get("actions_dim", 20))
        n = int(usr_args.get("env_cfg", {}).get("num_envs", 1))
        act = torch.zeros(n, dim, device="cuda")
        self.step_environment(task_env, act, usr_args)
        return False
