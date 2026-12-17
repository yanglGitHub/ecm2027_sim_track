"""ACT baseline policy wrapper for the ECM 2027 ChamberServiceTask sim track.

This module adapts the official LeRobot ACT checkpoint

    https://huggingface.co/rocochallenge2025/ecm27_sim_track

to the local ``BasePolicy`` interface used by ``scripts/run_policy_eval.sh``.

WHAT IS VERIFIED FROM SOURCE (do not guess these):
  * observation.state == robot joint_pos, 77 dims
    (robofinals/utils/lerobot_isaac_export.py::build_frame_from_policy_obs)
  * action is 20 dims = left arm pose(7) + right arm pose(7)
    + left gripper(1) + right gripper(1) + 4 wheel velocities
    (robofinals/modules/robots/galbot/galbot.py::preprocess_device_action)
  * policy camera keys are the ``*_rgb`` names listed in CAMERA_KEYS
    (robofinals/utils/lerobot_isaac_export.py::DEFAULT_LEROBOT_TELEOP_CAMERA_POLICY_KEYS)
  * the checkpoint ships its own normalizer in pretrained_model/, so do NOT
    recompute normalization from the dataset's stats.json (it is degenerate).
  * env.step() returns extras["is_success"] (robofinals/utils/monkey_patch.py)
  * MEAN_STD normalization is REQUIRED on both sides. The checkpoint's
    policy_preprocessor.json z-scores observation.state (std up to 3.8) and
    normalizes images with ImageNet mean/std; policy_postprocessor.json
    un-normalizes the action. LeRobot 0.6.1's canonical rollout
    (scripts/lerobot_eval.py, common/control_utils.predict_action) always runs
    both pipelines around the policy.
    Verified offline on recorded demonstrations (win_act_norm_test.py):
      with the pre/post processors : mean |a - a_demo| = 0.039
      without them (raw passthrough): mean |a - a_demo| = 0.770
    So skipping them makes the network see inputs ~std times too large and
    feeds a normalized value to the robot as a physical action.

WHAT IS ASSUMED / MUST BE CHECKED ON A REAL SIM HOST (see NOTES at bottom):
  * the exact lerobot version and ACT inference call signature.
  * whether the running env already emits ``*_rgb`` keys or only the raw
    camera names; both are handled defensively below.
  * gripper action sign convention. The dataset action[14:16] is in
    [0, 1.703]; Isaac Lab BinaryJointPositionAction uses <0 close / >=0 open.
    We pass the network output through unchanged and expose a flag to invert
    if evaluation shows the gripper is reversed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from policy.base import BasePolicy

# Policy-side camera names (must match the ACT checkpoint input_features).
CAMERA_KEYS: Tuple[str, ...] = (
    "first_person_camera_rgb",
    "left_hand_camera_rgb",
    "right_hand_camera_rgb",
)
# Fallbacks if the running env exposes raw camera names instead of *_rgb.
CAMERA_ALIASES: Dict[str, Tuple[str, ...]] = {
    "first_person_camera_rgb": ("first_person_camera", "head_camera"),
    "left_hand_camera_rgb": ("left_hand_camera", "left_wrist_camera"),
    "right_hand_camera_rgb": ("right_hand_camera", "right_wrist_camera"),
}
STATE_DIM = 77
ACTION_DIM = 20

# Hugging Face repo / revision used to fetch the default checkpoint.
DEFAULT_REPO_ID = "rocochallenge2025/ecm27_sim_track"
DEFAULT_REVISION = "main"
DEFAULT_CHECKPOINT = "checkpoint-40000"  # best recorded val loss (0.3723)


class ACTBaselinePolicy(BasePolicy):
    """Load the official ACT checkpoint and drive the chamber-service task.

    Config keys read from ``usr_args`` (all optional unless noted):
        checkpoint (str): path to a directory containing ``pretrained_model/``.
            If omitted, the checkpoint is downloaded from DEFAULT_REPO_ID.
        checkpoint_repo (str): HF repo id for the download fallback.
        checkpoint_revision (str): HF revision for the download fallback.
        checkpoint_name (str): sub-directory inside the repo, e.g. checkpoint-40000.
        device (str): "cuda" (default) or "cpu". Must match checkpoint config;
            the official config says device=cuda.
        action_device (str): where to put the action tensor for env.step().
            Default: "cuda". The template config uses device: cpu for physics,
            but BasePolicy.step_environment() hard-codes .cuda() for numpy
            actions -- we therefore pass a torch tensor on action_device and
            avoid that code path.
        invert_gripper (bool): if True, flip the sign of action[14:16].
        max_steps (int): rollout step cap. The task sets episode_length_s=300
            but the policy server disables the env timeout; we enforce it here.
        time_out_limit (int): alias for max_steps if max_steps is unset.
        verbose (bool): print per-episode diagnostics.
    """

    # ------------------------------------------------------------------ init
    def get_model(self, usr_args: Dict[str, Any]) -> Any:
        self.device = usr_args.get("device", "cuda")
        self.action_device = usr_args.get("action_device", self.device)
        self.invert_gripper = bool(usr_args.get("invert_gripper", False))
        self.max_steps = int(
            usr_args.get("max_steps", usr_args.get("time_out_limit", 1000))
        )
        self.verbose = bool(usr_args.get("verbose", False))
        # MEAN_STD (de)normalization around the network. The checkpoint ships
        # these statistics; skipping them is the single largest source of
        # action error we have measured (0.770 -> 0.039 mean L1 on demos).
        self.use_processors = bool(usr_args.get("use_processors", True))
        self._n_updates = 0

        ckpt = self._resolve_checkpoint(usr_args)
        self.model = self._load_lerobot_act(ckpt)
        self.preprocessor = None
        self.postprocessor = None
        if self.use_processors:
            self._load_processors(ckpt)
        return self.model

    def _load_processors(self, ckpt: Path) -> None:
        """Load the checkpoint's own policy_preprocessor/postprocessor pipelines.

        These hold the MEAN_STD statistics the network was trained with:
          * observation.state  : z-score (mean/std per joint, std up to ~3.8 rad)
          * observation.images.*: ImageNet mean/std
          * action             : un-normalize the network output
        LeRobot 0.6.1 applies both around every rollout; not doing so is a
        silent, large action error (see module docstring).
        """
        pretrained = ckpt / "pretrained_model"
        try:
            from lerobot.processor import DataProcessorPipeline
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "lerobot.processor.DataProcessorPipeline is required to apply the "
                "checkpoint normalizer. Install LeRobot 0.6.1 or pass "
                "use_processors=False to run un-normalized (not recommended)."
            ) from exc

        self.preprocessor = DataProcessorPipeline.from_pretrained(
            str(pretrained), config_filename="policy_preprocessor.json")
        self.postprocessor = DataProcessorPipeline.from_pretrained(
            str(pretrained), config_filename="policy_postprocessor.json")
        if self.verbose:
            print(f"[ACTBaselinePolicy] pre : "
                  f"{[type(s).__name__ for s in self.preprocessor.steps]}")
            print(f"[ACTBaselinePolicy] post: "
                  f"{[type(s).__name__ for s in self.postprocessor.steps]}")

    @staticmethod
    def _resolve_checkpoint(usr_args: Dict[str, Any]) -> Path:
        ckpt = usr_args.get("checkpoint")
        if ckpt:
            path = Path(ckpt).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"checkpoint path does not exist: {path}")
            return path

        # Lazy import: huggingface_hub is only needed for the download path.
        from huggingface_hub import snapshot_download

        repo = usr_args.get("checkpoint_repo", DEFAULT_REPO_ID)
        rev = usr_args.get("checkpoint_revision", DEFAULT_REVISION)
        name = usr_args.get("checkpoint_name", DEFAULT_CHECKPOINT)
        allow = [
            f"{name}/pretrained_model/*",
            f"README.md",
        ]
        root = Path(
            snapshot_download(
                repo_id=repo,
                revision=rev,
                allow_patterns=allow,
                local_dir=usr_args.get("checkpoint_download_dir"),
            )
        )
        return root / name

    @staticmethod
    def _load_lerobot_act(ckpt: Path) -> Any:
        """Load a LeRobot ACT policy from ``<ckpt>/pretrained_model``.

        The checkpoint directory contains config.json, model.safetensors and
        the normalizer state files. LeRobot 0.6.x exposes ``PreTrainedPolicy``
        subclasses (e.g. ACTPolicy) that can be constructed from config and
        weights; this helper supports the common entry points and fails loudly
        with a clear message so the integration can be fixed on the sim host.
        """
        pretrained = ckpt / "pretrained_model"
        if not pretrained.is_dir():
            raise FileNotFoundError(f"no pretrained_model/ inside checkpoint: {ckpt}")

        # LeRobot 0.6.1's ``policies/__init__`` imports the eo1 module, which
        # references ``transformers.utils.torch_compilable_check`` (only present
        # in newer transformers). Its local try/except is insufficient on some
        # builds, so provide a no-op stub before importing. This is harmless on
        # builds where the symbol already exists.
        try:
            import transformers.utils as _tf_utils

            if not hasattr(_tf_utils, "torch_compilable_check"):
                _tf_utils.torch_compilable_check = lambda f, *a, **k: f
        except ImportError:
            pass

        # Import path verified on LeRobot 0.6.1 in this Windows venv.
        # Older docs referenced ``lerobot.common.policies.act...`` which does
        # not exist in 0.6.1; keep it as a fallback for other builds.
        act_cls = None
        for _path in (
            "lerobot.policies.act.modeling_act",
            "lerobot.common.policies.act.modeling_act",
        ):
            try:
                _mod = __import__(_path, fromlist=["ACTPolicy"])
                act_cls = getattr(_mod, "ACTPolicy", None)
                if act_cls is not None:
                    break
            except ImportError:
                continue
        if act_cls is None:
            raise ImportError(
                "LeRobot ACT policy class not importable. Install the version used "
                "by the official checkpoint (model card says LeRobot 0.6.1) and "
                "verify the import path for ACTPolicy."
            )
        ACTPolicy = act_cls

        try:
            # Verified working path on LeRobot 0.6.1: from_pretrained on the
            # pretrained_model/ directory.
            return ACTPolicy.from_pretrained(str(pretrained))
        except (AttributeError, TypeError) as exc:  # pragma: no cover
            raise RuntimeError(
                "ACTPolicy.from_pretrained is unavailable in this LeRobot build. "
                "Construct the policy from config.json + model.safetensors and the "
                "normalizer state files in pretrained_model/ instead."
            ) from exc

    # -------------------------------------------------------------- interface
    def get_action(self) -> Any:
        """Return the most recent action predicted by :meth:`eval`."""
        return getattr(self, "_last_action", None)

    def reset_model(self) -> None:
        """Clear per-episode ACT state (action queue / temporal ensemble)."""
        self._n_updates = 0
        self._last_action = None
        reset = getattr(self.model, "reset", None)
        if callable(reset):
            reset()

    # ------------------------------------------------------------------- eval
    def eval(
        self,
        task_env: Any,
        observation: Dict[str, Any],
        usr_args: Dict[str, Any],
        video_writer: Any,
    ) -> bool:
        """Run one rollout and return whether the task succeeded."""
        self.reset_model()
        per_env_success = self._rollout(task_env, observation, video_writer)
        # The launcher consumes a bool / array-like; return the first env's flag.
        if torch.is_tensor(per_env_success):
            return bool(per_env_success.reshape(-1)[0].item())
        arr = np.asarray(per_env_success).reshape(-1)
        return bool(arr[0])

    def _rollout(
        self,
        task_env: Any,
        observation: Dict[str, Any],
        video_writer: Any,
    ) -> Any:
        success = None
        for step_idx in range(self.max_steps):
            batch = self._observation_to_batch(observation)
            batch_size = batch["observation.state"].shape[0]
            self._last_batch_size = batch_size

            with torch.inference_mode():
                action = self._predict(batch)

            action = self._postprocess_action(action, batch_size)
            self._last_action = action

            obs, terminated, extras = self.step_environment(task_env, action, self.usr_args)
            observation = obs

            if video_writer is not None:
                self.add_video_frame(video_writer, obs, CAMERA_KEYS)

            term = np.asarray(terminated).reshape(-1)
            if "is_success" in extras:
                succ = extras["is_success"]
                if torch.is_tensor(succ):
                    succ = succ.detach().cpu().numpy()
                success = np.asarray(succ).reshape(-1)
            elif np.any(term):
                success = term

            if success is not None and np.any(success):
                break
            if np.all(term):
                break

            if self.verbose and (step_idx + 1) % 50 == 0:
                print(f"[ACTBaselinePolicy] step {step_idx + 1}/{self.max_steps}")

        if success is None:
            shape = self._batch_size(observation)
            success = np.zeros(shape, dtype=bool)
        return success

    # ------------------------------------------------------------ observation
    @staticmethod
    def _find_obs(flat: Dict[str, Any], key: str) -> Any:
        if key in flat and flat[key] is not None:
            return flat[key]
        for alias in CAMERA_ALIASES.get(key, ()):
            if alias in flat and flat[alias] is not None:
                return flat[alias]
        raise KeyError(
            f"missing observation {key!r}; available keys: {sorted(flat.keys())}"
        )

    def _observation_to_batch(self, observation: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Build the batched LeRobot observation dict expected by ACT.

        LeRobot conventions: images are float32 (B, C, H, W) in [0, 1] *before*
        normalization, state is float32 (B, 77). When ``use_processors`` is on
        the returned dict has already been z-scored / ImageNet-normalized by the
        checkpoint's own preprocessor, so it is ready for the network.
        """
        flat: Dict[str, Any] = {}
        policy = observation.get("policy")
        if isinstance(policy, dict):
            flat.update(policy)
        gen = observation.get("embodiment_general_obs")
        if isinstance(gen, dict):
            for k, v in gen.items():
                flat.setdefault(k, v)

        batch: Dict[str, torch.Tensor] = {}

        state = self._find_obs(flat, "joint_pos")
        if torch.is_tensor(state):
            state_t = state.detach()
        else:
            state_t = torch.as_tensor(state)
        state_t = state_t.float()
        if state_t.ndim == 1:
            state_t = state_t.unsqueeze(0)  # (77,) -> (B=1, 77)
        # Keep the batch dimension; some policies use the server default num_envs=1.
        if state_t.ndim != 2 or state_t.shape[-1] != STATE_DIM:
            raise ValueError(
                f"joint_pos must have shape (B, {STATE_DIM}), got {tuple(state_t.shape)}"
            )
        batch["observation.state"] = state_t

        for key in CAMERA_KEYS:
            img = self._find_obs(flat, key)
            if torch.is_tensor(img):
                img_t = img.detach()
            else:
                img_t = torch.as_tensor(img)
            # Isaac Lab tiled cameras are typically (B, H, W, C) uint8 or float.
            if img_t.ndim == 4 and img_t.shape[-1] in (3, 4):
                img_t = img_t[..., :3].permute(0, 3, 1, 2)
            elif img_t.ndim == 3 and img_t.shape[-1] in (3, 4):
                img_t = img_t[..., :3].permute(2, 0, 1).unsqueeze(0)
            elif img_t.ndim == 4 and img_t.shape[1] in (3, 4):
                pass  # already (B, C, H, W)
            else:
                raise ValueError(f"unexpected image shape for {key}: {tuple(img_t.shape)}")
            if img_t.dtype == torch.uint8 or img_t.max() > 1.5:
                img_t = img_t.float() / 255.0
            else:
                img_t = img_t.float()
            img_t = img_t[:, :3]
            # ACT expects 224x224; the head camera is 640x480 in the raw env.
            if img_t.shape[-2:] != (224, 224):
                img_t = torch.nn.functional.interpolate(
                    img_t, size=(224, 224), mode="bilinear", align_corners=False
                )
            img_t = img_t.unsqueeze(0) if img_t.ndim == 3 else img_t
            batch[f"observation.images.{key}"] = img_t

        if self.preprocessor is not None:
            # The preprocessor adds the batch dim itself and moves to the policy
            # device; feed it CPU tensors to keep a single code path.
            raw = {k: v[0] if v.shape[0] == 1 else v for k, v in batch.items()}
            processed = self.preprocessor(raw)
            for k in list(batch):
                batch[k] = processed[k]
        else:
            for k in list(batch):
                batch[k] = batch[k].to(self.device)

        return batch

    @staticmethod
    def _batch_size(observation: Dict[str, Any]) -> int:
        policy = observation.get("policy") or {}
        for v in policy.values():
            if torch.is_tensor(v) and v.ndim >= 1:
                return int(v.shape[0])
            if isinstance(v, np.ndarray) and v.ndim >= 1:
                return int(v.shape[0])
        return 1

    # ------------------------------------------------------------------ action
    def _predict(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Call the ACT policy and return a (B, 20) action tensor."""
        # Most LeRobot policies expose predict(observation); a few use select_action.
        if hasattr(self.model, "predict"):
            out = self.model.predict(batch)
        elif hasattr(self.model, "select_action"):
            out = self.model.select_action(batch)
        else:  # pragma: no cover
            raise AttributeError("ACT model has neither predict() nor select_action()")
        if isinstance(out, dict):
            out = out.get("action")
        if out is None:
            raise RuntimeError("ACT policy returned no 'action'")
        if torch.is_tensor(out):
            return out.detach()
        return torch.as_tensor(out)

    def _postprocess_action(self, action: torch.Tensor, batch_size: int = 1) -> torch.Tensor:
        action = action.float().reshape(-1)[:ACTION_DIM]
        if action.numel() != ACTION_DIM:
            raise ValueError(f"ACT returned {action.numel()} actions, expected {ACTION_DIM}")
        if self.postprocessor is not None:
            # Undo MEAN_STD: the network outputs a normalized value, but the
            # robot consumes a physical one. DataProcessorPipeline loaded from
            # disk keeps the batch converter, so hand it a dict.
            out = self.postprocessor({"action": action.unsqueeze(0)})
            action = out["action"].reshape(-1)[:ACTION_DIM].detach()
        if self.invert_gripper:
            action = action.clone()
            action[14:16] *= -1.0
        # Pass a tensor on the configured action device; this avoids
        # BasePolicy.step_environment's hard-coded .cuda() numpy path.
        return action.unsqueeze(0).repeat(batch_size, 1).to(self.action_device)
