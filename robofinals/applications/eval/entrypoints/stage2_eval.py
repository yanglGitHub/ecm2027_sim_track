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

import numpy as np
import yaml

# Isaac Sim must be launched before anything that touches omni.
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
sys.path.append("./")


def _expand(value):
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def parse_args():
    p = argparse.ArgumentParser(description="Stage-2 closed-loop evaluation")
    p.add_argument("--config", required=True, help="Stage-2 evaluation YAML")
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--enable_cameras", action="store_true", default=False,
                   help="Must match the policy's observation requirements")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-json", default="./eval_result/stage2_eval.json")
    p.add_argument("--max-steps", type=int, default=0, help="Override horizon")
    return p.parse_args()


class Stage2Scorer:
    """Awards only the stage-2 (lift) and stage-3 (in box, at rest) criteria.

    Deliberately bypasses ``_stage_flags`` / the stage-1 gate, because the policy
    under test never opens the lid.
    """

    def __init__(self, task, env):
        self.task = task
        self.env = env

    def reset(self):
        # The task latches the part's resting pose on the first scoring step after
        # a reset; nothing to do here beyond letting _check_success run once.
        return None

    def __call__(self):
        import torch

        task, env = self.task, self.env
        old_pos = task._asset_pos_w(env, "Chamber002")
        if not bool(task._ref_valid[0]):
            return None

        ref = task._old_part_ref
        lifted = bool(old_pos[0, 2] >= ref[0, 2] + task.PART_LIFT_HEIGHT_M)
        in_box = bool(task._part_inside_box(env, old_pos)[0])

        still = True
        if task._prev_old_pos is not None and task._step_dt > 0.0:
            speed = torch.linalg.vector_norm(old_pos - task._prev_old_pos, dim=1) / task._step_dt
            still = bool(speed[0] <= task.STABLE_LIN_VEL)
        return lifted, bool(in_box and still)


def main():
    args = parse_args()
    _saved_argv = list(sys.argv)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key in ("checkpoint",):
        if key in cfg:
            cfg[key] = _expand(cfg[key])
    env_cfg = cfg.get("env_cfg") or {}
    if "layout" in env_cfg:
        env_cfg["layout"] = _expand(env_cfg["layout"])

    horizon = args.max_steps or int(cfg.get("horizon", 300))
    episodes = int(cfg.get("test_num", 1))
    force_lid_open = bool(cfg.get("lid_open_at_reset", True))
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"[stage2_eval] checkpoint={cfg['checkpoint']}")
    print(f"[stage2_eval] horizon={horizon} episodes={episodes} force_lid_open={force_lid_open}")

    # ---- launch the app + build the env through the project's own factory ----
    # NOTE: env_server builds its config via make_env_cfg(), which registers the gym
    # task and compiles the scene. Hand-rolling a DotDict here yields cfg.scene=None
    # and ManagerBasedRLEnv then fails on cfg.scene.num_envs. Reuse the same path.
    import gymnasium as gym  # noqa: F401  (registers gym envs on import)
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(argparse.Namespace(
        headless=args.headless,
        enable_cameras=args.enable_cameras,
        device=args.device,
        livestream=-1,
        kit_args="",
        anti_aliasing=0,
    ))
    simulation_app = launcher.app

    from robofinals.core.compat import CompatibilityLayer

    CompatibilityLayer(backend=env_cfg.get("physics_backend")).enable()

    # env_server's helpers read a module-level ``args_cli``; provide the bits they use.
    # It also parses sys.argv at import time, so neutralise argv first.
    sys.argv = [sys.argv[0]]
    from robofinals.applications.eval.entrypoints import env_server as _es

    sys.argv = _saved_argv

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
        "scene_backend": "local", "task_backend": "local", "device": args.device,
        "robot_scale": 1.0, "first_person_view": False, "disable_fabric": False,
        "num_envs": 1, "usd_simplify": False, "video": False, "for_rl": False,
        "variant": "Visual", "concatenate_terms": False, "distributed": False,
        "physics_backend": None, "seed": 42, "sources": None, "object_projects": None,
        "execute_mode": "eval", "replay_cfgs": {"add_camera_to_observation": True},
        "enable_full_local_scene": False, "enable_cameras": args.enable_cameras,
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
        # The success term owns the ChamberServiceTask instance in this codebase.
        for holder_name in ("unwrapped", ""):
            holder = getattr(env, holder_name) if holder_name else env
            if holder is None:
                continue
            tm = getattr(holder, "termination_manager", None)
            for term_name in list(getattr(tm, "active_terms", []) or []):
                if "success" in str(term_name).lower():
                    cand = tm.get_term(term_name)
                    if cand is not None:
                        task = cand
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
    policy_cls = getattr(importlib.import_module(module_name), class_name)
    policy = policy_cls(cfg)
    print("[stage2_eval] policy loaded")

    records = []
    import torch

    for ep in range(episodes):
        obs, _ = env.reset()

        if force_lid_open and getattr(task, "chamber", None) is not None:
            task.chamber.set_joint_state(1.0, 1.0, env, task.chamber.lid_joint_names)
            zero = torch.zeros(env.num_envs, env.action_space.shape[-1], device=env.device)
            for _ in range(5):
                env.step(zero)
            obs, _ = env.reset() if obs is None else (obs, None)

        if hasattr(policy, "reset_model"):
            policy.reset_model()

        p2_hit = p3_hit = False
        steps_used = 0
        for t in range(horizon):
            action = policy.get_action(obs)
            obs, _, _, _ = env.step(action)
            steps_used = t + 1
            m = scorer()
            if m is not None:
                p2, p3 = m
                p2_hit = p2_hit or p2
                p3_hit = p3_hit or p3
            if p3_hit:
                break

        rec = {"episode": ep, "p2_part_lifted": p2_hit,
               "p3_part_in_box_stable": p3_hit, "steps_used": steps_used}
        records.append(rec)
        print(f"[stage2_eval] ep{ep}: p2={p2_hit} p3={p3_hit} steps={steps_used}", flush=True)

    n = max(1, len(records))
    summary = {
        "checkpoint": cfg["checkpoint"],
        "instruction": cfg.get("instruction"),
        "horizon": horizon,
        "episodes": len(records),
        "p2_lift_rate": sum(r["p2_part_lifted"] for r in records) / n,
        "p3_in_box_rate": sum(r["p3_part_in_box_stable"] for r in records) / n,
        "records": records,
        "note": ("Stage-2 subtask only. P2 = old part raised >= PART_LIFT_HEIGHT_M; "
                 "P3 = part inside box and at rest. NOT comparable to the official "
                 "six-stage 13-point score."),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage2_eval] WROTE {out_json}")
    print(f"[stage2_eval] p2_lift_rate={summary['p2_lift_rate']:.1%} "
          f"p3_in_box_rate={summary['p3_in_box_rate']:.1%}")

    env.close()


if __name__ == "__main__":
    main()
