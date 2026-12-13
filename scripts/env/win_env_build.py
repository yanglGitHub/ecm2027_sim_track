"""Build the ChamberServiceTask environment IN-PROCESS on Windows native.

No bash, no IPC server: we replicate what env_server.make_env does but keep
everything in one process, which is the only way to get RTX cameras here.

Stages (controlled by EVAL_STAGE, default "build"):
  build   -> boot Kit, build env, reset, print observation keys/shapes
  teleop  -> build + drive the robot with a scripted (virtual) teleop device
  policy  -> build + load ACT checkpoint + roll out + report success

Environment variables:
  EVAL_STAGE      build | teleop | policy     (default build)
  EVAL_DEADLINE   watchdog seconds            (default 900)
  EVAL_MAX_STEPS  rollout step cap            (default 300)
  EVAL_CKPT       checkpoint dir
"""
import os
import sys
import threading
import time
import traceback

DROOT = r"D:\model\fabPM"
REPO = os.path.join(DROOT, "ecm2027_sim_track")
LAB = os.path.join(REPO, ".deps", "IsaacLab", "source")
OUT = os.path.join(DROOT, "offline_results")
CKPT = os.path.join(DROOT, "checkpoints", "ecm27_act", "checkpoint-40000")
os.makedirs(OUT, exist_ok=True)

STAGE = os.environ.get("EVAL_STAGE", "build").strip().lower()
DEADLINE = float(os.environ.get("EVAL_DEADLINE", "900"))
MAX_STEPS = int(os.environ.get("EVAL_MAX_STEPS", "300"))
CKPT = os.environ.get("EVAL_CKPT", CKPT)

# ---------------------------------------------------------------- watchdog
def _watchdog():
    time.sleep(DEADLINE)
    print(f"[WD] {DEADLINE:.0f}s exceeded -> hard exit", flush=True)
    os._exit(9)


threading.Thread(target=_watchdog, daemon=True).start()

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.2f}s] {msg}", flush=True)


# ---------------------------------------------------------------- preamble
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
os.environ["ACCEPT_EULA"] = "Y"
os.environ["PXR_WORK_THREAD_LIMIT"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def sanitize_path():
    kept, dropped = [], []
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if not p:
            continue
        try:
            if os.path.isdir(p):
                os.listdir(p)
            kept.append(p)
        except OSError:
            dropped.append(p)
    os.environ["PATH"] = os.pathsep.join(kept)
    return dropped


log(f"path dropped={sanitize_path()}")

for sub in ("warp", "omni", "xdg", "ov", "home", "optix"):
    os.makedirs(os.path.join(DROOT, "caches", sub), exist_ok=True)
os.environ["WARP_CACHE_PATH"] = os.path.join(DROOT, "caches", "warp")
os.environ["OPTIX_CACHE_PATH"] = os.path.join(DROOT, "caches", "optix")
os.environ["TMP"] = os.path.join(DROOT, "piptmp")
os.environ["TEMP"] = os.path.join(DROOT, "piptmp")

# RTX texture cache file: MUST be pre-created by the parent process.
texcache = os.path.join(os.path.expanduser("~"), "AppData", "Local", "ov",
                        "cache", "texturecache")
try:
    os.makedirs(texcache, exist_ok=True)
    cf = os.path.join(texcache, "_cache.json")
    if not os.path.exists(cf):
        with open(cf, "w") as f:
            f.write("{}")
    log(f"texture cache ready: {cf}")
except Exception as exc:
    log(f"texture cache prep WARNING: {type(exc).__name__}: {exc}")

# IsaacLab vendored source (pure python, 0 binaries) on sys.path
for _name in sorted(os.listdir(LAB)):
    _full = os.path.join(LAB, _name)
    if os.path.isdir(_full):
        sys.path.insert(0, _full)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "vendor", "isaaclab_arena"))
sys.path.insert(0, os.path.join(REPO, "policy"))
os.chdir(REPO)  # repo entry points assume repo root as cwd

# ---------------------------------------------------------------- boot Kit
from isaacsim import SimulationApp  # noqa: E402

log("booting Kit...")
app = SimulationApp({
    "headless": True,
    "enable_cameras": True,
    "width": 640,
    "height": 480,
})
log("Kit booted")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from robofinals.core.compat import CompatibilityLayer  # noqa: E402

CompatibilityLayer(backend="physx").enable()
log("compatibility layer enabled")

from isaaclab.app.settings_manager import get_settings_manager  # noqa: E402

get_settings_manager().set_bool("/isaaclab/cameras_enabled", True)

# ---------------------------------------------------------------- build env
log("=== building env config ===")
from robofinals.core.runtime.environment_factory import EnvironmentFactory  # noqa: E402
from robofinals.utils.env import ExecuteMode  # noqa: E402

ENV_KWARGS = dict(
    scene_backend="local",
    task_backend="local",
    task_name="ChamberServiceTask",
    robot_name="Galbot-Mobile",
    scene_name="robofinals/data/assets/Scene/scene04_1.usd",
    robot_scale=1.0,
    device="cpu",
    num_envs=1,
    use_fabric=True,
    first_person_view=False,
    enable_cameras=True,
    execute_mode=ExecuteMode.EVAL,
    usd_simplify=False,
    seed=42,
    sources=[],
    object_projects=[],
    replay_cfgs={"add_camera_to_observation": True},
    physics_backend="physx",
    enable_full_local_scene=True,
    init_robot_base_pos=[0.60, -0.85, 0.0],
    init_robot_base_ori=[0.0, 0.0, 1.5707963267948966],
    headless_mode=True,
)

env = None
env_cfg = None
try:
    env_cfg = EnvironmentFactory().compile_config_from_kwargs(dict(ENV_KWARGS))
    log(f"env_cfg compiled: {type(env_cfg).__name__}")
    env_cfg.terminations.time_out = None
    env_cfg.scene.num_envs = 1
except BaseException:
    log("ENV_CFG_FAILED")
    log(traceback.format_exc()[-3000:])
    app.close()
    sys.exit(2)

log("=== constructing env (this builds the 396-prim scene) ===")
from robofinals.core.runtime.isaac import lifecycle_env_from_config  # noqa: E402

try:
    adapter = lifecycle_env_from_config(
        env_cfg,
        env_name="Robocasa-ChamberServiceTask-Galbot-Mobile-v0",
        application="eval",
        task_name="ChamberServiceTask",
        robot_name="Galbot-Mobile",
        scene_name="robofinals/data/assets/Scene/scene04_1.usd",
        execute_mode="EVAL",
    )
    env = adapter
    log(f"env constructed: {type(env).__name__}")
    raw = getattr(env, "env", None)
    log(f"  raw env: {type(raw).__name__} num_envs={getattr(raw, 'num_envs', '?')}")
    log(f"  action_space={getattr(raw, 'action_space', None)}")
except BaseException:
    log("ENV_BUILD_FAILED")
    log(traceback.format_exc()[-4000:])
    app.close()
    sys.exit(3)

# ---------------------------------------------------------------- reset
log("=== resetting env ===")
try:
    out = env.reset(seed=42)
    obs, extras = out if isinstance(out, tuple) and len(out) == 2 else (out, {})
    log(f"reset OK; obs groups={list(obs.keys()) if isinstance(obs, dict) else type(obs)}")
    if isinstance(obs, dict):
        for group, terms in obs.items():
            if isinstance(terms, dict):
                for k, v in terms.items():
                    shape = tuple(v.shape) if hasattr(v, "shape") else type(v).__name__
                    dtype = getattr(v, "dtype", "")
                    log(f"    {group}.{k}: {shape} {dtype}")
            else:
                shape = tuple(terms.shape) if hasattr(terms, "shape") else type(terms).__name__
                log(f"    {group}: {shape}")
    if isinstance(extras, dict):
        log(f"    extras keys={list(extras.keys())}")
        if "task_instruction" in extras:
            log(f"    instruction={extras['task_instruction']!r}")
except BaseException:
    log("RESET_FAILED")
    log(traceback.format_exc()[-4000:])
    app.close()
    sys.exit(4)

# ---------------------------------------------------------------- stage: build
if STAGE == "build":
    log("=== STAGE=build: verifying step() and success plumbing ===")
    try:
        raw = env.env
        action_dim = int(np.prod(raw.action_space.shape[1:])) if len(raw.action_space.shape) > 1 \
            else int(np.prod(raw.action_space.shape))
        log(f"  action_dim={action_dim} space={raw.action_space}")
        zero = torch.zeros((raw.num_envs, action_dim), device=raw.device, dtype=torch.float32)
        for i in range(3):
            t = time.time()
            obs2, rew, term, trunc, ext2 = env.step(zero)
            log(f"  step {i}: {(time.time() - t) * 1000:.0f}ms rew={float(np.asarray(rew).reshape(-1)[0]):.3f} "
                f"term={np.asarray(term).reshape(-1).tolist()} "
                f"is_success={np.asarray(ext2.get('is_success', False)).reshape(-1).tolist() if isinstance(ext2, dict) else '?'}")
        log("BUILD_OK")
    except BaseException:
        log("STEP_FAILED")
        log(traceback.format_exc()[-4000:])
        app.close()
        sys.exit(5)

# ---------------------------------------------------------------- stage: teleop
elif STAGE == "teleop":
    log("=== STAGE=teleop: virtual teleop device ===")
    from robofinals.applications.teleop.virtual_device import (
        ScriptedTeleopDevice, make_virtual_action, CHAMBER_SERVICE_SCRIPT,
    )

    raw = env.env
    embodiment = raw.cfg.isaaclab_arena_env.embodiment
    device = ScriptedTeleopDevice(env=raw, script=CHAMBER_SERVICE_SCRIPT)
    log(f"  device: {type(device).__name__} steps_in_script={len(CHAMBER_SERVICE_SCRIPT)}")

    device.reset()
    success_seen = False
    max_steps = MAX_STEPS
    for step_idx in range(max_steps):
        action_dict = device.advance()
        action = embodiment.preprocess_device_action(action_dict, device)
        t = time.time()
        obs2, rew, term, trunc, ext2 = env.step(action)
        dt = time.time() - t
        succ = ext2.get("is_success") if isinstance(ext2, dict) else None
        succ_np = np.asarray(succ).reshape(-1) if succ is not None else np.zeros(1, bool)
        if step_idx % 25 == 0 or np.any(succ_np):
            log(f"  step {step_idx:4d} {dt * 1000:6.0f}ms success={succ_np.tolist()} "
                f"stage={device.stage_name()}")
        if np.any(succ_np):
            success_seen = True
            log(f"  *** SUCCESS at step {step_idx} ***")
            break
    log(f"TELEOP_DONE success={success_seen}")

# ---------------------------------------------------------------- stage: policy
elif STAGE == "policy":
    log("=== STAGE=policy: official ACT checkpoint ===")
    import transformers.utils as _tfu

    if not hasattr(_tfu, "torch_compilable_check"):
        _tfu.torch_compilable_check = lambda f, *a, **k: f

    from policy.act_baseline_policy import ACTBaselinePolicy

    usr_args = {
        "checkpoint": CKPT,
        "device": "cuda",
        "action_device": "cuda",
        "max_steps": MAX_STEPS,
        "invert_gripper": False,
        "verbose": True,
        "instruction": "Service the chamber",
    }
    t = time.time()
    policy = ACTBaselinePolicy(usr_args)
    log(f"  ACT loaded in {time.time() - t:.1f}s: {type(policy.model).__name__}")
    policy.reset_model()

    raw = env.env
    success_seen = False
    step_times = []
    for step_idx in range(MAX_STEPS):
        t = time.time()
        batch = policy._observation_to_batch(obs)
        with torch.inference_mode():
            action = policy._predict(batch)
        action = policy._postprocess_action(action, batch["observation.state"].shape[0])
        infer_dt = time.time() - t

        t = time.time()
        obs, rew, term, trunc, ext = env.step(action)
        step_dt = time.time() - t
        step_times.append(step_dt)

        succ = ext.get("is_success") if isinstance(ext, dict) else None
        succ_np = np.asarray(succ).reshape(-1) if succ is not None else np.zeros(1, bool)
        if step_idx % 20 == 0:
            a = action.detach().float().cpu().numpy().reshape(-1)
            log(f"  step {step_idx:4d} infer={infer_dt * 1000:6.0f}ms step={step_dt * 1000:6.0f}ms "
                f"succ={succ_np.tolist()} a[0:3]={np.round(a[0:3], 3).tolist()}")
        if np.any(succ_np):
            success_seen = True
            log(f"  *** SUCCESS at step {step_idx} ***")
            break
        if np.all(np.asarray(term).reshape(-1)):
            log(f"  terminated at step {step_idx}")
            break

    if step_times:
        log(f"  step timing: mean={np.mean(step_times) * 1000:.0f}ms "
            f"p90={np.percentile(step_times, 90) * 1000:.0f}ms")
    log(f"POLICY_DONE success={success_seen} steps={len(step_times)}")

log("=== closing ===")
try:
    app.close()
except BaseException:
    pass
log("SCRIPT_DONE")
