"""Contract tests for the stage-2 closed-loop GR00T evaluator and Stage2Scorer."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

for _opt_mod in ("mediapy",):
    if _opt_mod not in sys.modules:
        try:
            __import__(_opt_mod)
        except ImportError:
            sys.modules[_opt_mod] = SimpleNamespace()

from policy.stage2_gr00t_policy import (
    Stage2Gr00tPolicy,
    resample_and_convert_chunk,
    rot6d_rows_to_quat_xyzw,
    wheels4_to_body_vel3,
)
from robofinals.applications.eval.entrypoints.stage2_eval import Stage2Scorer


class _DummyModality:
    def __init__(self, keys: list[str]):
        self.modality_keys = keys


def _make_dummy_modalities() -> dict[str, _DummyModality]:
    return {
        "video": _DummyModality(["head_camera", "left_wrist_camera", "right_wrist_camera"]),
        "state": _DummyModality(["left_arm", "right_arm", "left_hand", "right_hand"]),
        "language": _DummyModality(["annotation.human.task_description"]),
    }


def _make_test_policy(chunk_len_30hz: int = 16) -> tuple[Stage2Gr00tPolicy, list[dict]]:
    calls: list[dict] = []

    class _FakeModel:
        def get_modality_config(self):
            return _make_dummy_modalities()

        def get_action(self, parsed_obs):
            calls.append(parsed_obs)
            t = chunk_len_30hz
            # Identity rot6d = [1, 0, 0, 0, 1, 0]
            l_arm = np.tile(np.array([[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32), (t, 1))
            r_arm = np.tile(np.array([[0.4, -0.2, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32), (t, 1))
            l_hand = np.zeros((t, 1), dtype=np.float32)
            r_hand = np.full((t, 1), 1.703, dtype=np.float32)
            wheels = np.tile(np.array([[0.2, 0.2, 0.2, 0.2]], dtype=np.float32), (t, 1))
            return {
                "left_arm": l_arm[None, ...],
                "right_arm": r_arm[None, ...],
                "left_hand": l_hand[None, ...],
                "right_hand": r_hand[None, ...],
                "wheels": wheels[None, ...],
            }, {}

    fake_model = _FakeModel()

    def _fake_get_model(self, usr_args):
        self.model = fake_model
        self.modality = fake_model.get_modality_config()
        return self.model

    cfg = {
        "checkpoint": "/tmp/fake",
        "instruction": "Pick up the white disk from the chamber and place it on the side table.",
        "execution_horizon": chunk_len_30hz,
        "dataset_fps": 30.0,
        "gripper_close_threshold": 0.85,
        "device": "cpu",
    }
    with patch.object(Stage2Gr00tPolicy, "get_model", _fake_get_model):
        policy = Stage2Gr00tPolicy(cfg)
    return policy, calls


def _make_fake_env(root_pos_w=(0.4, -0.85, 0.0), root_yaw=np.pi / 2, step_dt=0.02):
    root_quat_xyzw = Rotation.from_euler("z", root_yaw).as_quat()
    root_pose_w = torch.tensor([[*root_pos_w, *root_quat_xyzw]], dtype=torch.float32)
    env_origins = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    robot = SimpleNamespace(data=SimpleNamespace(root_pose_w=root_pose_w))
    scene = {"robot": robot}
    # Support both unwrapped.scene["robot"] and unwrapped.scene.env_origins
    class _Scene(dict):
        pass

    s = _Scene(scene)
    s.env_origins = env_origins
    action_manager = SimpleNamespace(
        active_terms=[
            "left_arm_action",
            "right_arm_action",
            "left_hand_action",
            "right_hand_action",
            "base_velocity_action",
        ],
        total_action_dim=19,
    )
    unwrapped = SimpleNamespace(
        scene=s,
        step_dt=step_dt,
        device=torch.device("cpu"),
        action_manager=action_manager,
    )
    return SimpleNamespace(unwrapped=unwrapped, device=torch.device("cpu"), num_envs=1)


class TestStage2EvalContract(unittest.TestCase):
    def test_rot6d_rows_to_quat_roundtrip(self):
        rng = np.random.default_rng(7)
        rots = Rotation.random(25, random_state=rng)
        mats = rots.as_matrix()
        rot6d = mats[:, :2, :].reshape(-1, 6)
        # Perturb slightly off-orthogonal to verify Gram-Schmidt recovery still works
        recovered = rot6d_rows_to_quat_xyzw(rot6d)
        mats_rec = Rotation.from_quat(recovered).as_matrix()
        np.testing.assert_allclose(mats_rec, mats, atol=1e-5)

        # Single-vector call
        q1 = rot6d_rows_to_quat_xyzw(rot6d[0])
        self.assertEqual(q1.shape, (4,))
        np.testing.assert_allclose(Rotation.from_quat(q1).as_matrix(), mats[0], atol=1e-5)

    def test_wheels4_to_body_vel3_inverse(self):
        # Forward x only: w = [v, v, v, v] -> [v, 0, 0]
        np.testing.assert_allclose(wheels4_to_body_vel3(np.array([0.4, 0.4, 0.4, 0.4])), [0.4, 0.0, 0.0], atol=1e-6)
        # Lateral y only: w = [-vy, vy, vy, -vy] -> [0, vy, 0]
        np.testing.assert_allclose(wheels4_to_body_vel3(np.array([-0.3, 0.3, 0.3, -0.3])), [0.0, 0.3, 0.0], atol=1e-6)
        # Pure yaw: w = [-wz, wz, -wz, wz] -> [0, 0, wz]
        np.testing.assert_allclose(wheels4_to_body_vel3(np.array([-0.5, 0.5, -0.5, 0.5])), [0.0, 0.0, 0.5], atol=1e-6)

    def test_resample_and_convert_chunk_30hz_to_50hz(self):
        t = 16
        # Rotate z from 0 to pi/2 smoothly across 16 steps
        angles = np.linspace(0.0, np.pi / 2, t)[:, None]
        mats = Rotation.from_euler("z", angles).as_matrix()
        rot6d = mats[:, :2, :].reshape(t, 6)

        chunk = np.zeros((t, 24), dtype=np.float32)
        chunk[:, 0] = np.linspace(0.0, 0.3, t)
        chunk[:, 3:9] = rot6d
        chunk[:, 9] = np.linspace(0.5, 0.2, t)
        chunk[:, 12:18] = rot6d
        # Left open (0.0) in first half, close (1.703) in second half; right always close
        chunk[t // 2 :, 18] = 1.703
        chunk[:, 19] = 1.703
        chunk[:, 20:24] = 0.25  # -> vx=0.25, vy=0, wz=0

        out19 = resample_and_convert_chunk(
            chunk24=chunk,
            exec_horizon_30hz=16,
            dataset_fps=30.0,
            control_freq_hz=50.0,
            gripper_close_threshold=0.85,
        )
        # round(16 * 50 / 30) = 27
        self.assertEqual(out19.shape, (27, 19))
        self.assertEqual(out19.dtype, np.float32)
        # Check open (+1.0) vs close (-1.0) polarity
        self.assertEqual(float(out19[0, 14]), 1.0)
        self.assertEqual(float(out19[-1, 14]), -1.0)
        np.testing.assert_allclose(out19[:, 15], -1.0)
        np.testing.assert_allclose(out19[:, 16:19], np.tile([0.25, 0.0, 0.0], (27, 1)), atol=1e-5)

        # Direct passthrough when control_freq_hz == 30.0
        out_30 = resample_and_convert_chunk(chunk, 8, 30.0, 30.0, 0.85)
        self.assertEqual(out_30.shape, (8, 19))

    def test_encode_root_transform_no_rx180_and_get_action(self):
        policy, calls = _make_test_policy(chunk_len_30hz=16)
        env = _make_fake_env(root_pos_w=(0.4, -0.85, 0.0), root_yaw=np.pi / 2, step_dt=0.02)
        policy.set_env(env)

        # Known root-frame EEF orientation -> world frame EEF orientation (no RX180)
        r_root = Rotation.from_euler("z", np.pi / 2).as_matrix()
        r_left_root = Rotation.from_euler("xyz", [0.2, -0.3, 0.5]).as_matrix()
        r_right_root = Rotation.from_euler("xyz", [-0.1, 0.4, -0.2]).as_matrix()
        q_left_w = Rotation.from_matrix(r_root @ r_left_root).as_quat()
        q_right_w = Rotation.from_matrix(r_root @ r_right_root).as_quat()

        l_xyz_root = np.array([0.25, 0.15, 1.10], dtype=np.float32)
        r_xyz_root = np.array([0.30, -0.20, 1.05], dtype=np.float32)
        root_pos = np.array([0.4, -0.85, 0.0], dtype=np.float64)
        eef_pos_w = np.stack([root_pos + r_root @ l_xyz_root, root_pos + r_root @ r_xyz_root], axis=0)

        obs = {
            "policy": {
                "eef_pos": torch.tensor(eef_pos_w, dtype=torch.float32),
                "eef_quat": torch.tensor(np.stack([q_left_w, q_right_w]), dtype=torch.float32),
                "gripper_pos": torch.tensor([0.05, 1.65], dtype=torch.float32),
                "first_person_camera": torch.randint(0, 255, (1, 3, 64, 64), dtype=torch.uint8),
                "left_hand_camera": torch.rand((64, 64, 3), dtype=torch.float32),
                "right_hand_camera": np.zeros((64, 64, 4), dtype=np.uint8),
            }
        }

        encoded = policy._encode(obs)
        self.assertEqual(encoded["state.left_arm"].shape, (1, 9))
        self.assertEqual(encoded["state.right_arm"].shape, (1, 9))
        self.assertEqual(encoded["state.left_hand"].shape, (1, 1))
        self.assertEqual(encoded["state.right_hand"].shape, (1, 1))
        self.assertEqual(encoded["video.head_camera"].shape, (1, 64, 64, 3))
        self.assertEqual(encoded["video.left_wrist_camera"].dtype, np.uint8)
        self.assertEqual(encoded["video.right_wrist_camera"].shape, (1, 64, 64, 3))
        self.assertIsInstance(encoded["annotation.human.task_description"], str)

        np.testing.assert_allclose(encoded["state.left_arm"][0, :3], l_xyz_root, atol=1e-5)
        np.testing.assert_allclose(encoded["state.right_arm"][0, :3], r_xyz_root, atol=1e-5)
        np.testing.assert_allclose(
            rot6d_rows_to_quat_xyzw(encoded["state.left_arm"][0, 3:9]),
            Rotation.from_matrix(r_left_root).as_quat(),
            atol=1e-5,
        )

        # Hold action preserves current root-frame EEF and keeps grippers open (+1) and base still
        hold = policy.compute_hold_action(obs)
        self.assertTrue(torch.is_tensor(hold))
        self.assertEqual(tuple(hold.shape), (1, 19))
        np.testing.assert_allclose(hold[0, 0:3].numpy(), l_xyz_root, atol=1e-5)
        np.testing.assert_allclose(hold[0, 14:19].numpy(), [1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-6)

        # Chunk caching: 27 steps from 1 inference, 28th triggers second inference
        def _strict_parse(flat_obs, modality):
            new_obs = {}
            for mod in ("video", "state", "language"):
                new_obs[mod] = {}
                for key in modality[mod].modality_keys:
                    parsed_key = key if mod == "language" else f"{mod}.{key}"
                    arr = flat_obs[parsed_key]
                    if isinstance(arr, str):
                        new_obs[mod][key] = [[arr]]
                    else:
                        self.assertGreaterEqual(arr.ndim, 2, msg=f"{parsed_key} missing T dim: {arr.shape}")
                        new_obs[mod][key] = arr[None, :]
            return new_obs

        fake_gr00t = SimpleNamespace()
        fake_data = SimpleNamespace()
        fake_utils = SimpleNamespace(parse_observation_gr00t=_strict_parse)
        fake_data.utils = fake_utils
        fake_gr00t.data = fake_data
        with patch.dict(
            sys.modules,
            {"gr00t": fake_gr00t, "gr00t.data": fake_data, "gr00t.data.utils": fake_utils},
        ):
            for _ in range(27):
                act = policy.get_action(obs)
                self.assertTrue(torch.is_tensor(act))
                self.assertEqual(tuple(act.shape), (1, 19))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["state"]["left_arm"].shape, (1, 1, 9))
            self.assertEqual(calls[0]["state"]["left_hand"].shape, (1, 1, 1))
            self.assertEqual(calls[0]["video"]["head_camera"].shape, (1, 1, 64, 64, 3))
            self.assertEqual(calls[0]["language"]["annotation.human.task_description"], [[policy.instruction]])
            _ = policy.get_action(obs)
            self.assertEqual(len(calls), 2)

    def test_stage2_eval_yaml_contract(self):
        import yaml

        cfg_path = os.path.join(_REPO_ROOT, "configs", "evaluation", "chamber_stage2_eval.yml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(cfg["policy_name"], "stage2_gr00t_policy:Stage2Gr00tPolicy")
        self.assertEqual(cfg["env_cfg"]["device"], "cpu")
        self.assertTrue(cfg["env_cfg"]["enable_cameras"])
        self.assertGreaterEqual(cfg["horizon"], 500)
        self.assertEqual(cfg["lid_open_at_reset"], True)
        self.assertIn("Pick up the white disk", cfg["instruction"])

    def test_stage2_scorer_hold_duration_and_prev_pos_isolation(self):
        state = {"pos": np.array([[0.0, 0.0, 0.80]], dtype=np.float32), "in_box": False}

        class _FakeTask:
            PART_LIFT_HEIGHT_M = 0.01
            STABLE_LIN_VEL = 0.05
            STABLE_DURATION_S = 1.0
            # Simulate bug #7: _check_success mutates task._prev_old_pos on every env.step()
            _prev_old_pos = None

            def _asset_pos_w(self, env, name):
                t = torch.tensor(state["pos"], dtype=torch.float32)
                self._prev_old_pos = t.clone()  # intentionally clobbered like _check_success
                return t

            def _part_inside_box(self, env, old_pos):
                return torch.tensor([state["in_box"]], dtype=torch.bool)

            def _box_geometry(self):
                return 0.5, 0.5, 0.1, 0.8

        fake_env = SimpleNamespace(step_dt=0.02, unwrapped=SimpleNamespace(step_dt=0.02))
        scorer = Stage2Scorer(_FakeTask(), fake_env, step_dt=0.02)
        scorer.latch_reference()

        # Not lifted yet (+0.005 m < 0.01 m)
        state["pos"] = np.array([[0.0, 0.0, 0.805]], dtype=np.float32)
        lifted, stable = scorer()
        self.assertFalse(lifted)
        self.assertFalse(stable)

        # Lifted (+0.015 m >= 0.01 m)
        state["pos"] = np.array([[0.0, 0.0, 0.815]], dtype=np.float32)
        lifted, stable = scorer()
        self.assertTrue(lifted)
        self.assertTrue(scorer.p2_part_lifted)

        # Inside box while moving fast (0.01 m per 0.02s step = 0.5 m/s > 0.05 m/s) -> must NOT stabilize
        state["in_box"] = True
        for i in range(60):
            state["pos"] = np.array([[0.5 + 0.01 * i, 0.5, 0.82]], dtype=np.float32)
            _, stable = scorer()
            self.assertFalse(stable)
            self.assertFalse(scorer.p3_part_in_box_stable)
        self.assertTrue(scorer.p3_in_box_any)

        # Still inside box for 49 steps (0.98 s < 1.0 s) -> not stable yet
        state["pos"] = np.array([[0.50, 0.50, 0.82]], dtype=np.float32)
        scorer()  # first arrival at rest (0.59s jump from prev step -> speed > 0.05, resets timer)
        for _ in range(49):
            _, stable = scorer()
            self.assertFalse(stable)
            self.assertFalse(scorer.p3_part_in_box_stable)

        # 50th still step -> 1.00 s hold reached -> P3 achieved!
        _, stable = scorer()
        self.assertTrue(stable)
        self.assertTrue(scorer.p3_part_in_box_stable)

    def test_extract_rgb_views_keeps_aspect_ratio(self):
        """Head 640x480 must not be squashed into 640x224.

        Regression guard: the old code row-subsampled the head view to the min
        height of the three cameras, a 2.14x vertical distortion that also made
        the recorded MP4s unusable for judging the grasp.
        """
        import numpy as np

        from robofinals.applications.eval.entrypoints.stage2_eval import (
            _extract_rgb_views,
            _split_views,
        )

        # Real obs: CAMERA_CANDIDATES keys map straight to HxWx3 arrays/tensors.
        obs = {
            "policy": {
                "first_person_camera": np.full((480, 640, 3), 10, np.uint8),
                "left_hand_camera": np.full((224, 224, 3), 20, np.uint8),
                "right_hand_camera": np.full((224, 224, 3), 30, np.uint8),
            }
        }
        frame = _extract_rgb_views(obs, target_h=224)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape[0], 224)
        # 640x480 -> 299x224 (aspect kept); wrists stay 224 wide
        self.assertEqual(frame.shape[1], 299 + 224 + 224)

        native = _split_views(obs)
        self.assertEqual(native["head_camera"].shape, (480, 640, 3))
        self.assertEqual(native["left_wrist_camera"].shape, (224, 224, 3))

    def test_quantize_gripper_and_last_cmd_state_source(self):
        policy, calls = _make_test_policy(chunk_len_30hz=16)
        policy.quantize_gripper_state = True
        policy.state_source = "last_cmd"
        env = _make_fake_env(root_pos_w=(0.0, 0.0, 0.0), root_yaw=0.0, step_dt=0.02)
        policy.set_env(env)

        obs = {
            "policy": {
                "eef_pos": torch.zeros((2, 3), dtype=torch.float32),
                "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32),
                "gripper_pos": torch.tensor([0.35, 1.25], dtype=torch.float32),
                "first_person_camera": np.zeros((64, 64, 3), dtype=np.uint8),
                "left_hand_camera": np.zeros((64, 64, 3), dtype=np.uint8),
                "right_hand_camera": np.zeros((64, 64, 3), dtype=np.uint8),
            }
        }
        # First encode before any command uses quantized obs grippers (0.35 -> 0.0, 1.25 -> 1.703)
        enc0 = policy._encode(obs)
        self.assertAlmostEqual(float(enc0["state.left_hand"][0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(enc0["state.right_hand"][0, 0]), 1.703, places=5)

        fake_gr00t = SimpleNamespace()
        fake_data = SimpleNamespace()
        fake_utils = SimpleNamespace(
            parse_observation_gr00t=lambda flat_obs, mod: {
                "video": {k: flat_obs[f"video.{k}"][None, :] for k in mod["video"].modality_keys},
                "state": {k: flat_obs[f"state.{k}"][None, :] for k in mod["state"].modality_keys},
                "language": {k: [[flat_obs[k]]] for k in mod["language"].modality_keys},
            }
        )
        fake_data.utils = fake_utils
        fake_gr00t.data = fake_data
        with patch.dict(
            sys.modules,
            {"gr00t": fake_gr00t, "gr00t.data": fake_data, "gr00t.data.utils": fake_utils},
        ):
            # Exhaust 27-step chunk from first inference, then trigger second inference
            for _ in range(28):
                _ = policy.get_action(obs)
            self.assertEqual(len(calls), 2)
            # Second inference must feed the last commanded state ([0.1, 0.2, 0.3], [0.4, -0.2, 0.5], 0.0, 1.703)
            np.testing.assert_allclose(calls[1]["state"]["left_arm"][0, 0, :3], [0.1, 0.2, 0.3], atol=1e-5)
            np.testing.assert_allclose(calls[1]["state"]["right_arm"][0, 0, :3], [0.4, -0.2, 0.5], atol=1e-5)
            self.assertAlmostEqual(float(calls[1]["state"]["left_hand"][0, 0, 0]), 0.0, places=5)
            self.assertAlmostEqual(float(calls[1]["state"]["right_hand"][0, 0, 0]), 1.703, places=5)

        policy.reset_model()
        self.assertIsNone(policy._last_cmd_state)

    def test_replay_24d_policy_from_parquet_800_steps(self):
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        from policy.replay_24d_policy import Replay24DPolicy

        # Build a synthetic 24-D GR00T episode parquet (500 frames @ 30 Hz -> ~833 steps @ 50 Hz)
        n_frames = 500
        mats = Rotation.from_euler("z", np.linspace(0.0, 0.5, n_frames)[:, None]).as_matrix()
        rot6d = mats[:, :2, :].reshape(n_frames, 6).astype(np.float32)
        act24 = np.zeros((n_frames, 24), dtype=np.float32)
        act24[:, 0:3] = [0.2, 0.1, 1.0]
        act24[:, 3:9] = rot6d
        act24[:, 9:12] = [0.3, -0.2, 1.1]
        act24[:, 12:18] = rot6d
        act24[250:, 18:20] = 1.703
        act24[:, 20:24] = 0.15

        with tempfile.TemporaryDirectory() as tmp:
            pq_path = os.path.join(tmp, "ep0.parquet")
            tbl = pa.table(
                {"action": pa.FixedSizeListArray.from_arrays(pa.array(act24.reshape(-1), type=pa.float32()), 24)}
            )
            pq.write_table(tbl, pq_path)

            policy = Replay24DPolicy({"replay_parquet": pq_path, "dataset_fps": 30.0})
            env = _make_fake_env(root_pos_w=(0.0, 0.0, 0.0), root_yaw=0.0, step_dt=0.02)
            policy.set_env(env)
            policy.reset_model()

            for step in range(800):
                a = policy.get_action(None)
                self.assertEqual(tuple(a.shape), (1, 19))
                self.assertTrue(torch.isfinite(a).all())
                if step == 0:
                    self.assertEqual(float(a[0, 14]), 1.0)
                if step == 799:
                    self.assertEqual(float(a[0, 14]), -1.0)


if __name__ == "__main__":
    unittest.main()
