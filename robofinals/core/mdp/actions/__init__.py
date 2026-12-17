"""Action terms exported by robofinals.core.mdp.

LOCAL WINDOWS PATCH (2026-11-25): the upstream file eagerly imports every action
term, including G1/Pink/X7S terms that require ``pinocchio`` and ``pink``. Those
optional dependencies are not installed in our Windows venv and are irrelevant to
the Galbot ChamberServiceTask. Import them defensively so ``import
robofinals.core.mdp`` succeeds without them.
"""

from .dex_retartgeting_action import DexRetargetingAction, DexRetargetingActionCfg  # noqa: F401, F403
from .wuji_retartgeting_action import WujiRetargetingAction, WujiRetargetingActionCfg  # noqa: F401, F403
from .leg_position_action import LegPositionAction, LegPositionActionCfg
from .joint_position_map_action import JointPositionMapAction, JointPositionMapActionCfg
from .rel_joint_action import RelJointPositionAction, RelJointPositionActionCfg
from .ur5_newton_action import UR5NewtonAction, UR5NewtonActionCfg
from .ur5_gripper_debug_action import UR5GripperDebugAction, UR5GripperDebugActionCfg
from .threshold_binary_joint_action import ThresholdBinaryJointPositionAction, ThresholdBinaryJointPositionActionCfg
from .quantized_interpolated_joint_action import (
    QuantizedInterpolatedJointPositionAction,
    QuantizedInterpolatedJointPositionActionCfg,
)
from .galbot_base_velocity_action import GalbotBaseVelocityAction, GalbotBaseVelocityActionCfg  # noqa: F401

__all__ = [
    "DexRetargetingAction",
    "DexRetargetingActionCfg",
    "WujiRetargetingAction",
    "WujiRetargetingActionCfg",
    "LegPositionAction",
    "LegPositionActionCfg",
    "JointPositionMapAction",
    "JointPositionMapActionCfg",
    "RelJointPositionAction",
    "RelJointPositionActionCfg",
    "UR5NewtonAction",
    "UR5NewtonActionCfg",
    "UR5GripperDebugAction",
    "UR5GripperDebugActionCfg",
    "ThresholdBinaryJointPositionAction",
    "ThresholdBinaryJointPositionActionCfg",
    "QuantizedInterpolatedJointPositionAction",
    "QuantizedInterpolatedJointPositionActionCfg",
    "GalbotBaseVelocityAction",
    "GalbotBaseVelocityActionCfg",
]


def __getattr__(name: str):
    """Lazy/optional imports: G1 (pinocchio/pink), Pink, X7S, tactile variants.

    If the optional dependency is missing, raise AttributeError (not
    ImportError) so callers using ``getattr(mdp, name, None)`` get a clean None.
    """
    try:
        return _lazy_getattr(name)
    except (ImportError, ModuleNotFoundError) as exc:
        raise AttributeError(
            f"module {__name__!r} has no usable attribute {name!r} "
            f"(optional dependency missing: {exc})"
        ) from exc


def _lazy_getattr(name: str):
    if name in {"WujiRetargetingTactileAction", "WujiRetargetingTactileActionCfg"}:
        from .wuji_retartgeting_action_tactile import (
            WujiRetargetingTactileAction,
            WujiRetargetingTactileActionCfg,
        )

        return {
            "WujiRetargetingTactileAction": WujiRetargetingTactileAction,
            "WujiRetargetingTactileActionCfg": WujiRetargetingTactileActionCfg,
        }[name]
    if name in {"G1Action", "G1ActionCfg"}:
        from .g1_action import G1Action, G1ActionCfg

        return {"G1Action": G1Action, "G1ActionCfg": G1ActionCfg}[name]
    if name in {"G1DecoupledWBCAction", "G1DecoupledWBCActionCfg"}:
        from .decoupled_wbc_action import G1DecoupledWBCAction, G1DecoupledWBCActionCfg

        return {
            "G1DecoupledWBCAction": G1DecoupledWBCAction,
            "G1DecoupledWBCActionCfg": G1DecoupledWBCActionCfg,
        }[name]
    if name in {"G1TactileAction", "G1TactileActionCfg"}:
        from .g1_action_tactile import G1TactileAction, G1TactileActionCfg

        return {
            "G1TactileAction": G1TactileAction,
            "G1TactileActionCfg": G1TactileActionCfg,
        }[name]
    if name in {"PinkAction", "PinkActionCfg"}:
        from .pink_action import PinkAction, PinkActionCfg

        return {"PinkAction": PinkAction, "PinkActionCfg": PinkActionCfg}[name]
    if name in {"WrappedX7SPinocchioIKAction", "WrappedX7SPinocchioIKCfg"}:
        from .x7s_action import WrappedX7SPinocchioIKAction, WrappedX7SPinocchioIKCfg

        return {
            "WrappedX7SPinocchioIKAction": WrappedX7SPinocchioIKAction,
            "WrappedX7SPinocchioIKCfg": WrappedX7SPinocchioIKCfg,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
