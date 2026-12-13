"""Resolve env-construction dependencies INSIDE a booted Kit process.

The repo modules that `parse_env_cfg` needs all import `omni`/`carb`, so they
can only be imported after SimulationApp boots. Booting costs ~15 s, so instead
of one boot per missing package we boot once and loop:

    try import -> ModuleNotFoundError -> install -> retry

Installs go through win_install_wheel.py (pure-python zip extraction) or
win_install_sdist.py when a package publishes no wheel, because pip's resolver
hangs on every index on this host.

Run:  python win_resolve_in_kit.py
"""
import os
import subprocess
import sys
import time
import traceback

DROOT = r"D:\model\fabPM"
REPO = os.path.join(DROOT, "ecm2027_sim_track")
LAB = os.path.join(REPO, ".deps", "IsaacLab", "source")
PY = os.path.join(DROOT, ".venv_win", "Scripts", "python.exe")

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
os.environ["ACCEPT_EULA"] = "Y"
os.environ["TMP"] = os.path.join(DROOT, "piptmp")
os.environ["TEMP"] = os.path.join(DROOT, "piptmp")

for sub in ("warp", "omni", "xdg", "ov", "home", "optix"):
    os.makedirs(os.path.join(DROOT, "caches", sub), exist_ok=True)
os.environ["WARP_CACHE_PATH"] = os.path.join(DROOT, "caches", "warp")
os.environ["OPTIX_CACHE_PATH"] = os.path.join(DROOT, "caches", "optix")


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


sanitize_path()

texcache = os.path.join(os.path.expanduser("~"), "AppData", "Local", "ov",
                        "cache", "texturecache")
try:
    os.makedirs(texcache, exist_ok=True)
    cf = os.path.join(texcache, "_cache.json")
    if not os.path.exists(cf):
        with open(cf, "w") as f:
            f.write("{}")
except Exception:
    pass

for _name in sorted(os.listdir(LAB)):
    _full = os.path.join(LAB, _name)
    if os.path.isdir(_full):
        sys.path.insert(0, _full)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "vendor", "isaaclab_arena"))
sys.path.insert(0, os.path.join(REPO, "policy"))
os.chdir(REPO)

from isaacsim import SimulationApp  # noqa: E402

print("booting Kit for dependency resolution...", flush=True)
app = SimulationApp({"headless": True, "enable_cameras": True, "width": 320, "height": 240})
print("Kit booted", flush=True)

from robofinals.core.compat import CompatibilityLayer  # noqa: E402

CompatibilityLayer(backend="physx").enable()

# module name -> distribution name on PyPI. A tuple pins an exact version;
# this matters for the hydra stack, where mismatched omegaconf/antlr4 pairs
# install "successfully" and then fail at import time.
MODULE_TO_DIST = {
    "hydra": ("hydra-core", "1.3.2"),
    "omegaconf": ("omegaconf", "2.3.0"),
    "antlr4": ("antlr4-python3-runtime", "4.9.3"),
    "prettytable": ("prettytable", None),
    "lazy_loader": ("lazy_loader", None),
    "lazy_import": ("lazy_import", "0.2.2"),
    "six": ("six", "1.17.0"),
    "yaml": ("pyyaml", None),
    "cv2": ("opencv-python", None),
    "PIL": ("pillow", None),
    "scipy": ("scipy", None),
    "h5py": ("h5py", None),
    "tqdm": ("tqdm", None),
    "termcolor": ("termcolor", None),
    "trimesh": ("trimesh", None),
    "transformers": ("transformers", None),
    "mediapy": ("mediapy", None),
    "pygame": ("pygame", None),
    "pinocchio": ("pin", None),
    "einops": ("einops", None),
    "draccus": ("draccus", None),
    "av": ("av", None),
    "torchvision": ("torchvision", None),
    "imageio": ("imageio", None),
    "zmq": ("pyzmq", None),
    "cloudpickle": ("cloudpickle", None),
    "pynput": ("pynput", None),
    "gymnasium": ("gymnasium", None),
    "tensordict": ("tensordict", None),
    "safetensors": ("safetensors", None),
    "datasets": ("datasets", None),
    "huggingface_hub": ("huggingface-hub", None),
    "diffusers": ("diffusers", None),
    "accelerate": ("accelerate", None),
}

TARGETS = [
    "robofinals.utils.env",
    "robofinals.core.env_builder.env_builder",
    "robofinals.core.orchestrate.orchestrate",
    "robofinals.utils.object_utils",
    "robofinals.utils.place_utils.env_utils",
    "robofinals_tasks.chamber_service_task",
]


def install(dist, version=None):
    wheel_args = [dist] + (["--version", version] if version else [])
    sdist_args = [dist] + (["--version", version] if version else [])
    # 2026-11-24 目录整理后，安装器统一放在 scripts/install/。
    install_dir = os.path.join(DROOT, "scripts", "install")
    for script, args in (("win_install_wheel.py", wheel_args),
                         ("win_install_sdist.py", sdist_args)):
        r = subprocess.run([PY, os.path.join(install_dir, script)] + args,
                           capture_output=True, text=True, timeout=400)
        out = ((r.stdout or "") + (r.stderr or ""))[-300:]
        print(f"    [{script}] rc={r.returncode} {out.strip()[-200:]}", flush=True)
        if r.returncode == 0:
            return True
    return False


t0 = time.time()
tried = set()
for rnd in range(30):
    print(f"\n=== round {rnd} ({time.time() - t0:.0f}s) ===", flush=True)
    pending = []
    for mod in TARGETS:
        try:
            __import__(mod)
            print(f"  OK    {mod}", flush=True)
        except ModuleNotFoundError as exc:
            missing = (exc.name or "").split(".")[0]
            print(f"  MISS  {mod} -> {missing}", flush=True)
            pending.append(missing)
        except BaseException as exc:
            print(f"  ERR   {mod} ({type(exc).__name__}: {str(exc)[:160]})", flush=True)
    if not pending:
        print("\nALL_TARGETS_IMPORTABLE", flush=True)
        break

    progressed = False
    for missing in dict.fromkeys(pending):
        if missing in tried:
            continue
        dist = MODULE_TO_DIST.get(missing)
        if dist is None:
            print(f"  [skip] unmapped module '{missing}'", flush=True)
            continue
        dist_name, dist_ver = dist if isinstance(dist, tuple) else (dist, None)
        tried.add(missing)
        print(f"  -> installing {dist_name}{'==' + dist_ver if dist_ver else ''} "
              f"for '{missing}'", flush=True)
        if install(dist_name, dist_ver):
            progressed = True
            break
    if not progressed:
        print("\nSTUCK: remaining unresolved:", flush=True)
        for m in dict.fromkeys(pending):
            print(f"  {m}", flush=True)
        break

# Final full env-cfg attempt with tracebacks.
print("\n=== final parse_env_cfg attempt ===", flush=True)
try:
    from robofinals.core.runtime.environment_factory import EnvironmentFactory
    from robofinals.utils.env import ExecuteMode

    cfg = EnvironmentFactory().compile_config_from_kwargs(dict(
        scene_backend="local", task_backend="local", task_name="ChamberServiceTask",
        robot_name="Galbot-Mobile",
        scene_name="robofinals/data/assets/Scene/scene04_1.usd",
        robot_scale=1.0, device="cpu", num_envs=1, use_fabric=True,
        first_person_view=False, enable_cameras=True,
        execute_mode=ExecuteMode.EVAL, usd_simplify=False, seed=42,
        sources=[], object_projects=[],
        replay_cfgs={"add_camera_to_observation": True},
        physics_backend="physx", enable_full_local_scene=True,
        init_robot_base_pos=[0.60, -0.85, 0.0],
        init_robot_base_ori=[0.0, 0.0, 1.5707963267948966],
        headless_mode=True,
    ))
    print(f"ENV_CFG_OK {type(cfg).__name__}", flush=True)
except BaseException:
    print("ENV_CFG_STILL_FAILING", flush=True)
    print(traceback.format_exc()[-3000:], flush=True)

app.close()
print("RESOLVER_DONE", flush=True)
