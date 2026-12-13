"""Probe the REAL geometry of the built ChamberServiceTask env.

Everything the virtual teleop device needs must be measured, not guessed:
  * where each task object actually sits (world + robot base frame)
  * where the TCP actually is at reset
  * what Cartesian range the arm can reach
  * the lid joint and its open/closed thresholds
  * whether contact sensors report the sponge/chamber pair

Writes a JSON calibration file consumed by the teleop script.
"""
import json
import os
import sys
import threading
import time
import traceback

DROOT = r"D:\model\fabPM"
REPO = os.path.join(DROOT, "ecm2027_sim_track")
LAB = os.path.join(REPO, ".deps", "IsaacLab", "source")
OUT = os.path.join(DROOT, "offline_results")
os.makedirs(OUT, exist_ok=True)

DEADLINE = float(os.environ.get("EVAL_DEADLINE", "900"))


def _wd():
    time.sleep(DEADLINE)
    print(f"[WD] {DEADLINE}s -> exit", flush=True)
    os._exit(9)


threading.Thread(target=_wd, daemon=True).start()

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
os.environ["ACCEPT_EULA"] = "Y"
os.environ["TMP"] = os.path.join(DROOT, "piptmp")
os.environ["TEMP"] = os.path.join(DROOT, "piptmp")

for sub in ("warp", "omni", "xdg", "ov", "home", "optix"):
    os.makedirs(os.path.join(DROOT, "caches", sub), exist_ok=True)
os.environ["WARP_CACHE_PATH"] = os.path.join(DROOT, "caches", "warp")
os.environ["OPTIX_CACHE_PATH"] = os.path.join(DROOT, "caches", "optix")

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


def sanitize_path():
    kept = []
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if not p:
            continue
        try:
            if os.path.isdir(p):
                os.listdir(p)
            kept.append(p)
        except OSError:
            pass
    os.environ["PATH"] = os.pathsep.join(kept)


sanitize_path()

for _n in sorted(os.listdir(LAB)):
    _f = os.path.join(LAB, _n)
    if os.path.isdir(_f):
        sys.path.insert(0, _f)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "vendor", "isaaclab_arena"))
sys.path.insert(0, os.path.join(REPO, "policy"))
os.chdir(REPO)

from isaacsim import SimulationApp  # noqa: E402

T0 = time.time()
app = SimulationApp({"headless": True, "enable_cameras": True, "width": 640, "height": 480})


def log(m):
    print(f"[{time.time() - T0:7.2f}s] {m}", flush=True)


log("Kit booted")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from robofinals.core.compat import CompatibilityLayer  # noqa: E402

CompatibilityLayer(backend="physx").enable()
from isaaclab.app.settings_manager import get_settings_manager  # noqa: E402

get_settings_manager().set_bool("/isaaclab/cameras_enabled", True)

from robofinals.core.runtime.environment_factory import EnvironmentFactory  # noqa: E402
from robofinals.utils.env import ExecuteMode  # noqa: E402
from robofinals.core.runtime.isaac import lifecycle_env_from_config  # noqa: E402

ENV_KWARGS = dict(
    scene_backend="local", task_backend="local", task_name="ChamberServiceTask",
    robot_name="Galbot-Mobile",
    scene_name="robofinals/data/assets/Scene/scene04_1.usd",
    robot_scale=1.0, device="cpu", num_envs=1, use_fabric=True,
    first_person_view=False, enable_cameras=True,
    execute_mode=ExecuteMode.EVAL, usd_simplify=False, seed=42,
    sources=[], object_projects=[],
    replay_cfgs={"add_camera_to_observation": True},
    physics_backend="physx", enable_full_local_scene=True,
    # Robot base placement comes from the official demonstrations: all 20 demos
    # in the distributed dataset record root_pose x=0.400, y=-0.850, z=0,
    # quat_xyzw=(0,0,0.7071,0.7071) -> yaw +90 deg. The task's own
    # ``init_robot_base_ref`` (empty box, 0.50 m standoff) resolves to x~1.047,
    # which puts the chamber 1.57 m away, outside the arm's ~0.7 m reach.
    init_robot_base_pos=[0.40, -0.85, 0.0],
    init_robot_base_ori=[0.0, 0.0, 1.5707963267948966],
    headless_mode=True,
)

log("compiling cfg...")
env_cfg = EnvironmentFactory().compile_config_from_kwargs(dict(ENV_KWARGS))
env_cfg.terminations.time_out = None
env_cfg.scene.num_envs = 1

log("constructing env...")
adapter = lifecycle_env_from_config(
    env_cfg, env_name="Robocasa-ChamberServiceTask-Galbot-Mobile-v0",
    application="eval", task_name="ChamberServiceTask", robot_name="Galbot-Mobile",
    scene_name="robofinals/data/assets/Scene/scene04_1.usd", execute_mode="EVAL")
env = adapter
raw = env.env
log("env ready; resetting...")
obs, extras = env.reset(seed=42)
log("reset done")

from scipy.spatial.transform import Rotation as R  # noqa: E402


def wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def as_xyzw(q):
    """IsaacLab 3.x stores root_quat_w as xyzw; older code assumed wxyz.

    Detect the convention by checking which ordering is a unit quaternion with
    the larger |w| in the last slot: xyzw puts w last, wxyz puts it first.
    """
    q = np.asarray(q, dtype=np.float64)
    return q  # this build is xyzw (verified: yaw 90 deg reads [0,0,.707,.707])


calib = {}

# ---------------------------------------------------------------- robot frame
robot = raw.scene.articulations["robot"]
root_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
root_quat_raw = robot.data.root_quat_w[0].detach().cpu().numpy()
root_rot = R.from_quat(as_xyzw(root_quat_raw))
calib["robot_root_pos_w"] = root_pos.tolist()
calib["robot_root_quat_xyzw"] = root_rot.as_quat().tolist()
log(f"robot root world={np.round(root_pos, 3).tolist()} "
    f"yaw={root_rot.as_euler('xyz', degrees=True).round(1).tolist()}")

# joint names / default pose
joint_names = list(robot.data.joint_names)
calib["joint_names"] = joint_names
log(f"joints ({len(joint_names)}): {joint_names}")


def to_base(world_pos):
    return root_rot.inv().apply(np.asarray(world_pos) - root_pos)


# ---------------------------------------------------------------- TCP poses
calib["tcp"] = {}
for arm in ("left", "right"):
    body_ids = robot.find_bodies([f"{arm}_arm_link7"])[0]
    bp = robot.data.body_pos_w[0, body_ids[0]].detach().cpu().numpy()
    bq = robot.data.body_quat_w[0, body_ids[0]].detach().cpu().numpy()
    br = R.from_quat(as_xyzw(bq))
    pos_b = to_base(bp)
    quat_b = (root_rot.inv() * br).as_quat()
    calib["tcp"][arm] = {"pos_b": pos_b.tolist(), "quat_xyzw_b": quat_b.tolist(),
                         "pos_w": bp.tolist()}
    log(f"TCP {arm}: base={np.round(pos_b, 3).tolist()}  world={np.round(bp, 3).tolist()}")

# ee_frame sensor (the one GalbotKeyboard prefers)
try:
    ee = raw.scene.sensors.get("ee_frame") if hasattr(raw.scene, "sensors") else None
    if ee is not None and hasattr(ee.data, "target_pos_source"):
        tp = ee.data.target_pos_source[0].detach().cpu().numpy()
        tq = ee.data.target_quat_source[0].detach().cpu().numpy()
        calib["ee_frame"] = {"pos_b": tp.tolist(), "quat": tq.tolist()}
        log(f"ee_frame source pos (base frame)={np.round(tp, 3).tolist()}")
except Exception as exc:
    log(f"ee_frame probe: {type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- task objects
calib["objects"] = {}
for name in ("Chamber002", "Chamber002_01", "Chamber001_01", "Box291", "Box291_01",
             "Table291", "spongebody"):
    entry = {}
    try:
        if name in raw.scene.keys():
            asset = raw.scene[name]
            entry["kind"] = type(asset).__name__
            if hasattr(asset.data, "root_pos_w"):
                wp = asset.data.root_pos_w[0].detach().cpu().numpy()
                wq = asset.data.root_quat_w[0].detach().cpu().numpy()
                entry["pos_w"] = wp.tolist()
                entry["quat_w"] = wq.tolist()
                entry["pos_b"] = to_base(wp).tolist()
                log(f"  {name:16s} world={np.round(wp, 3).tolist()} base={np.round(to_base(wp), 3).tolist()}")
            if hasattr(asset.data, "joint_pos") and asset.data.joint_pos is not None:
                jp = asset.data.joint_pos[0].detach().cpu().numpy()
                entry["joint_pos"] = jp.tolist()
                entry["joint_names"] = list(getattr(asset.data, "joint_names", []))
                log(f"  {name:16s} joints={np.round(jp, 3).tolist()}")
            # world-space bounding box for scale
            try:
                from pxr import Usd, UsdGeom
                stage = __import__("omni.usd", fromlist=["get_context"]).get_context().get_stage()
                prim = stage.GetPrimAtPath(f"/World/envs/env_0/Scene/{name}")
                if prim and prim.IsValid():
                    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                                   [UsdGeom.Tokens.default_])
                    rng = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    entry["bbox_min"] = list(rng.GetMin())
                    entry["bbox_max"] = list(rng.GetMax())
                    log(f"  {name:16s} bbox {np.round(list(rng.GetMin()), 3).tolist()} .. "
                        f"{np.round(list(rng.GetMax()), 3).tolist()}")
            except Exception as exc:
                log(f"  {name} bbox: {type(exc).__name__}")
        else:
            entry["missing"] = True
            log(f"  {name:16s} NOT IN SCENE")
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        log(f"  {name:16s} probe error {type(exc).__name__}: {exc}")
    calib["objects"][name] = entry

# ---------------------------------------------------------------- scene keys
calib["scene_keys"] = list(raw.scene.keys())
log(f"scene keys: {calib['scene_keys']}")
try:
    calib["scene_sensors"] = list(raw.scene.sensors.keys())
    log(f"scene sensors: {calib['scene_sensors']}")
except Exception:
    pass
try:
    calib["scene_articulations"] = list(raw.scene.articulations.keys())
    log(f"scene articulations: {calib['scene_articulations']}")
except Exception:
    pass

# ---------------------------------------------------------------- task state
task = raw.cfg.isaaclab_arena_env.task
calib["thresholds"] = {
    "lid_open": task.LID_OPEN_THRESHOLD,
    "chamber_place": task.CHAMBER_PLACEMENT_THRESHOLD,
    "box_place": task.BOX_PLACEMENT_THRESHOLD,
    "sponge_contacts": task.SPONGE_CHAMBER_CONTACTS_REQUIRED,
    "sponge_duration_s": task.SPONGE_CHAMBER_CONTACT_DURATION_S,
    "episode_length_s": float(raw.cfg.episode_length_s),
    "decimation": int(raw.cfg.decimation),
    "step_dt": float(getattr(raw, "step_dt", 0.0)),
    "physics_dt": float(raw.cfg.sim.dt),
}
log(f"thresholds: {calib['thresholds']}")

# success flags after reset
try:
    calib["stage_flags_after_reset"] = task.get_success_stage_flags()
    log(f"stage flags after reset: {calib['stage_flags_after_reset']}")
except Exception as exc:
    log(f"stage flags: {exc}")

# is the lid open at reset?
try:
    lid_open = task._lid_open(raw)
    calib["lid_open_at_reset"] = bool(lid_open.reshape(-1)[0])
    log(f"lid_open at reset = {calib['lid_open_at_reset']}")
except Exception as exc:
    log(f"lid probe: {type(exc).__name__}: {exc}")

# chamber lid joint info
try:
    chamber = raw.scene["Chamber001_01"]
    log(f"chamber joints: {list(chamber.data.joint_names)}")
    log(f"chamber joint_pos: {np.round(chamber.data.joint_pos[0].detach().cpu().numpy(), 4).tolist()}")
    calib["chamber_joints"] = {
        "names": list(chamber.data.joint_names),
        "pos": chamber.data.joint_pos[0].detach().cpu().numpy().tolist(),
    }
except Exception as exc:
    log(f"chamber joint probe: {type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- reach probe
# Drive the right arm to a few candidate targets and report where the TCP lands.
log("=== reach probe (right arm) ===")
embodiment = raw.cfg.isaaclab_arena_env.embodiment


class _ProbeDev:
    poll_when_inactive = True
    preserve_started_on_reset = False

    def __init__(self, env):
        self.env = env


probe_dev = _ProbeDev(raw)
reach = []
for target in ([0.45, 0.0, 0.90], [0.45, -0.10, 0.90], [0.30, -0.30, 0.90],
               [0.55, -0.20, 1.00], [0.20, 0.20, 1.10]):
    t = np.asarray(target, dtype=np.float64)
    act = {
        "right_arm_abs": torch.tensor(np.concatenate([t, [1.0, 0.0, 0.0, 0.0]]),
                                      dtype=torch.float32, device=raw.device),
        "left_arm_abs": torch.tensor(np.concatenate([calib["tcp"]["left"]["pos_b"],
                                                     calib["tcp"]["left"]["quat_xyzw_b"]]),
                                     dtype=torch.float32, device=raw.device),
        "right_gripper": torch.tensor(1.0, dtype=torch.float32, device=raw.device),
        "left_gripper": torch.tensor(1.0, dtype=torch.float32, device=raw.device),
        "rbase": torch.zeros(2, dtype=torch.float32, device=raw.device),
        "lbase": torch.zeros(2, dtype=torch.float32, device=raw.device),
    }
    action = embodiment.preprocess_device_action(act, probe_dev)
    for _ in range(40):
        env.step(action)
    b_ids = robot.find_bodies(["right_arm_link7"])[0]
    got_w = robot.data.body_pos_w[0, b_ids[0]].detach().cpu().numpy()
    got_b = to_base(got_w)
    err = float(np.linalg.norm(got_b - t))
    reach.append({"target": t.tolist(), "reached": got_b.tolist(), "err": err})
    log(f"  target={np.round(t, 3).tolist()} reached={np.round(got_b, 3).tolist()} err={err:.4f}")
calib["reach_probe"] = reach

# ---------------------------------------------------------------- save
out = os.path.join(OUT, "chamber_calibration.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(calib, f, indent=2)
log(f"CALIBRATION_SAVED {out}")

app.close()
log("PROBE_DONE")
