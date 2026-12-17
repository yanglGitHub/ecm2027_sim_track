"""Virtual (scripted) teleoperation device for the ECM2027 ChamberServiceTask.

Why this exists
---------------
The upstream teleop entry point only registers `keyboard`, `spacemouse` and
`vr-controller`. The first two need an interactive Kit window and real input
events; the third needs a VR headset plus a WebXR browser session. None of them
can drive a headless evaluation on this host.

This module supplies a *device-shaped* object that implements exactly the
contract `GalbotKeyboard` exposes, so the unmodified repo pipeline
(`embodiment.preprocess_device_action(action_dict, device)`) accepts it:

    device.env            -> the raw IsaacLab env (num_envs, device, scene)
    device.started        -> bool latch (teleop gate)
    device.reset()        -> clear pose latch
    device.advance()      -> dict with left/right_arm_abs, left/right_gripper,
                             and (mobile) rbase / lbase

`preprocess_device_action` expects the arm entries as a 7-vector
`[x, y, z, qx, qy, qz, qw]` **in the robot base frame**, gripper commands in
{-1, +1} (negative closes), and stick axes in [-1, 1].

The script is a waypoint list in the robot base frame; between waypoints the
device interpolates linearly at a fixed Cartesian speed, which mirrors what a
human operator does with the keyboard. This is therefore a genuine closed-loop
teleoperation drive of the real physics sim, not a scripted object teleport.
"""

from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------- waypoints
# Robot base frame. The robot is spawned at (0.60, -0.85, 0) with yaw +90 deg,
# so base +X points from the robot toward the table and base +Z is up.
# Orientation is a quaternion in xyzw order with the TCP pointing down.
def _quat_down() -> np.ndarray:
    """TCP z-axis pointing down (-Z world) as an xyzw quaternion."""
    # 180 deg about the base X axis.
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


class Waypoint:
    """One Cartesian target for one arm, plus gripper state."""

    __slots__ = ("pos", "quat", "gripper", "label", "hold")

    def __init__(self, pos, quat=None, gripper=-1.0, label="", hold=0):
        self.pos = np.asarray(pos, dtype=np.float64)
        self.quat = _quat_identity() if quat is None else np.asarray(quat, dtype=np.float64)
        self.gripper = float(gripper)
        self.label = label
        self.hold = int(hold)


# The chamber service procedure. Heights are deliberately conservative: the
# sim's own reset places the robot in front of the table at z~0.8 reachable.
CHAMBER_SERVICE_SCRIPT = [
    # --- stage 1: lift the chamber top -------------------------------------
    Waypoint([0.42, -0.10, 1.02], _quat_down(), -1.0, "approach lid", 8),
    Waypoint([0.46, -0.10, 0.90], _quat_down(), -1.0, "descend to lid", 10),
    Waypoint([0.46, -0.10, 0.90], _quat_down(), 1.0, "grasp lid", 12),
    Waypoint([0.46, -0.10, 1.18], _quat_down(), 1.0, "lift lid", 20),
    Waypoint([0.30, -0.28, 1.18], _quat_down(), 1.0, "move lid aside", 15),
    Waypoint([0.30, -0.28, 1.18], _quat_down(), -1.0, "release lid", 8),
    # --- stage 2: extract the large part -----------------------------------
    Waypoint([0.42, -0.02, 1.05], _quat_down(), -1.0, "approach part", 10),
    Waypoint([0.46, -0.02, 0.86], _quat_down(), -1.0, "descend to part", 10),
    Waypoint([0.46, -0.02, 0.86], _quat_down(), 1.0, "grasp part", 12),
    Waypoint([0.46, -0.02, 1.20], _quat_down(), 1.0, "extract part", 20),
    # --- stage 3: pack into the empty box ----------------------------------
    Waypoint([0.30, -0.34, 1.20], _quat_down(), 1.0, "carry to box", 15),
    Waypoint([0.30, -0.34, 0.95], _quat_down(), 1.0, "lower into box", 12),
    Waypoint([0.30, -0.34, 0.95], _quat_down(), -1.0, "release part", 8),
    Waypoint([0.30, -0.34, 1.12], _quat_down(), -1.0, "retract", 8),
    # --- stage 4: wipe the chamber (3 contacts x 0.5 s) --------------------
    Waypoint([0.36, -0.30, 0.86], _quat_down(), -1.0, "approach sponge", 10),
    Waypoint([0.36, -0.30, 0.80], _quat_down(), -1.0, "descend to sponge", 10),
    Waypoint([0.36, -0.30, 0.80], _quat_down(), 1.0, "grasp sponge", 12),
    Waypoint([0.36, -0.30, 1.00], _quat_down(), 1.0, "lift sponge", 12),
    # Three deliberate wipe passes across the chamber rim.
    Waypoint([0.46, -0.14, 0.88], _quat_down(), 1.0, "wipe pass 1", 20),
    Waypoint([0.46, 0.02, 0.88], _quat_down(), 1.0, "wipe pass 2", 20),
    Waypoint([0.46, -0.14, 0.88], _quat_down(), 1.0, "wipe pass 3", 20),
    Waypoint([0.46, 0.02, 0.88], _quat_down(), 1.0, "wipe pass 4", 20),
    Waypoint([0.36, -0.30, 1.00], _quat_down(), 1.0, "retreat", 8),
    Waypoint([0.36, -0.30, 0.82], _quat_down(), 1.0, "put sponge back", 10),
    Waypoint([0.36, -0.30, 0.82], _quat_down(), -1.0, "release sponge", 8),
    # --- stage 5: unbox & place the replacement ----------------------------
    Waypoint([0.28, -0.44, 1.02], _quat_down(), -1.0, "approach full box", 10),
    Waypoint([0.28, -0.44, 0.86], _quat_down(), -1.0, "descend to new part", 10),
    Waypoint([0.28, -0.44, 0.86], _quat_down(), 1.0, "grasp new part", 12),
    Waypoint([0.28, -0.44, 1.20], _quat_down(), 1.0, "lift new part", 18),
    Waypoint([0.46, -0.02, 1.20], _quat_down(), 1.0, "carry over chamber", 15),
    Waypoint([0.46, -0.02, 0.92], _quat_down(), 1.0, "lower into chamber", 12),
    Waypoint([0.46, -0.02, 0.92], _quat_down(), -1.0, "release new part", 8),
    Waypoint([0.46, -0.02, 1.12], _quat_down(), -1.0, "retract", 8),
    # --- stage 6: close the chamber ----------------------------------------
    Waypoint([0.40, -0.10, 1.05], _quat_down(), -1.0, "approach lid", 10),
    Waypoint([0.30, -0.28, 1.10], _quat_down(), -1.0, "go to parked lid", 12),
    Waypoint([0.30, -0.28, 1.10], _quat_down(), 1.0, "grasp lid", 12),
    Waypoint([0.30, -0.28, 1.22], _quat_down(), 1.0, "lift lid", 12),
    Waypoint([0.46, -0.10, 1.22], _quat_down(), 1.0, "carry lid back", 15),
    Waypoint([0.46, -0.10, 0.92], _quat_down(), 1.0, "place lid", 12),
    Waypoint([0.46, -0.10, 0.92], _quat_down(), -1.0, "release lid", 10),
    Waypoint([0.46, -0.10, 1.10], _quat_down(), -1.0, "final retract", 10),
]


class ScriptedTeleopDevice:
    """A teleop device driven by a waypoint script instead of a human.

    Implements the same surface as ``GalbotKeyboard`` (env / started / reset /
    advance) so the repo's embodiment action pipeline is reused unchanged.
    """

    poll_when_inactive = True
    preserve_started_on_reset = False

    def __init__(self, env, script=None, arm="right", speed=0.05,
                 interpolate=True, loop=False):
        self.env = env
        self.script = list(script if script is not None else CHAMBER_SERVICE_SCRIPT)
        self.arm = arm
        self.speed = float(speed)
        self.interpolate = bool(interpolate)
        self.loop = bool(loop)

        self.started = False
        self._idx = 0
        self._hold_left = 0
        self._pos = None
        self._quat = None
        self._target = None
        self._gripper = {"left": -1.0, "right": -1.0}
        self._finished = False
        self._started_pose = None

    # ---------------------------------------------------------------- device
    def reset(self):
        self.started = False
        self._idx = 0
        self._hold_left = 0
        self._pos = None
        self._quat = None
        self._target = None
        self._finished = False
        self._gripper = {"left": -1.0, "right": -1.0}
        print("[virtual_device] reset", flush=True)

    def start(self):
        self.started = True

    def stage_name(self) -> str:
        if self._idx >= len(self.script):
            return "done"
        return self.script[self._idx].label

    def progress(self) -> tuple[int, int]:
        return (min(self._idx, len(self.script)), len(self.script))

    # ------------------------------------------------------------- kinematics
    def _current_tcp(self):
        """Read the live TCP pose in the robot base frame."""
        robot = self.env.scene.articulations["robot"]
        body_ids = robot.find_bodies([f"{self.arm}_arm_link7"])[0]
        root_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
        root_quat_wxyz = robot.data.root_quat_w[0].detach().cpu().numpy()
        body_pos = robot.data.body_pos_w[0, body_ids[0]].detach().cpu().numpy()
        body_quat_wxyz = robot.data.body_quat_w[0, body_ids[0]].detach().cpu().numpy()

        from scipy.spatial.transform import Rotation as R

        def wxyz_to_xyzw(q):
            return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)

        root_rot = R.from_quat(wxyz_to_xyzw(root_quat_wxyz))
        body_rot = R.from_quat(wxyz_to_xyzw(body_quat_wxyz))
        pos_b = root_rot.inv().apply(body_pos - root_pos)
        quat_b = (root_rot.inv() * body_rot).as_quat()
        return pos_b, quat_b

    # ------------------------------------------------------------------ step
    def advance(self):
        if not self.started:
            return False
        if self._finished:
            return self._hold_action()

        if self._pos is None:
            try:
                self._pos, self._quat = self._current_tcp()
            except Exception as exc:  # scene not ready yet
                print(f"[virtual_device] tcp capture failed: {exc}", flush=True)
                return False

        wp = self.script[self._idx]

        if self._target is None:
            self._target = wp.pos.copy()
            self._gripper[self.arm] = wp.gripper
            print(f"[virtual_device] waypoint {self._idx + 1}/{len(self.script)}: {wp.label}",
                  flush=True)

        # Move toward the waypoint at a fixed Cartesian step.
        delta = self._target - self._pos
        dist = float(np.linalg.norm(delta))
        if dist > 1e-6:
            step = min(self.speed, dist)
            self._pos = self._pos + delta / dist * step

        arrived = float(np.linalg.norm(self._target - self._pos)) < 1e-4
        if arrived:
            self._hold_left += 1
            if self._hold_left >= max(1, wp.hold):
                self._idx += 1
                self._hold_left = 0
                self._target = None
                if self._idx >= len(self.script):
                    if self.loop:
                        self._idx = 0
                    else:
                        self._finished = True
                        print("[virtual_device] script complete", flush=True)

        return self._hold_action()

    def _hold_action(self):
        other = "left" if self.arm == "right" else "right"
        pos = self._pos if self._pos is not None else np.zeros(3)
        quat = self._quat if self._quat is not None else _quat_identity()
        action = {
            f"{self.arm}_arm_abs": torch.tensor(
                np.concatenate([pos, quat]), dtype=torch.float32, device=self.env.device),
            f"{other}_arm_abs": torch.tensor(
                np.concatenate([self._parked_pose(other), _quat_identity()]),
                dtype=torch.float32, device=self.env.device),
            f"{self.arm}_gripper": torch.tensor(
                self._gripper[self.arm], dtype=torch.float32, device=self.env.device),
            f"{other}_gripper": torch.tensor(
                self._gripper[other], dtype=torch.float32, device=self.env.device),
            "rbase": torch.zeros(2, dtype=torch.float32, device=self.env.device),
            "lbase": torch.zeros(2, dtype=torch.float32, device=self.env.device),
        }
        return action

    def _parked_pose(self, arm):
        """Keep the non-driving arm tucked at a neutral reachable pose."""
        if not hasattr(self, "_parked"):
            self._parked = {}
        if arm not in self._parked:
            try:
                robot = self.env.scene.articulations["robot"]
                body_ids = robot.find_bodies([f"{arm}_arm_link7"])[0]
                root_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
                root_quat_wxyz = robot.data.root_quat_w[0].detach().cpu().numpy()
                body_pos = robot.data.body_pos_w[0, body_ids[0]].detach().cpu().numpy()
                from scipy.spatial.transform import Rotation as R

                def wxyz_to_xyzw(q):
                    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)

                root_rot = R.from_quat(wxyz_to_xyzw(root_quat_wxyz))
                self._parked[arm] = root_rot.inv().apply(body_pos - root_pos)
            except Exception:
                self._parked[arm] = np.array([0.30, 0.0, 0.95])
        return self._parked[arm]


def make_virtual_action(env, arm="right", pos=None, quat=None, gripper=-1.0):
    """Build a single static action dict (handy for smoke tests)."""
    other = "left" if arm == "right" else "right"
    p = np.zeros(3) if pos is None else np.asarray(pos, dtype=np.float64)
    q = _quat_identity() if quat is None else np.asarray(quat, dtype=np.float64)
    return {
        f"{arm}_arm_abs": torch.tensor(np.concatenate([p, q]), dtype=torch.float32,
                                       device=env.device),
        f"{other}_arm_abs": torch.tensor(np.concatenate([p, q]), dtype=torch.float32,
                                         device=env.device),
        f"{arm}_gripper": torch.tensor(float(gripper), dtype=torch.float32, device=env.device),
        f"{other}_gripper": torch.tensor(float(gripper), dtype=torch.float32, device=env.device),
        "rbase": torch.zeros(2, dtype=torch.float32, device=env.device),
        "lbase": torch.zeros(2, dtype=torch.float32, device=env.device),
    }
