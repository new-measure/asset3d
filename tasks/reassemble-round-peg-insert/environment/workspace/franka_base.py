"""Pre-configured Franka Emika Panda + tabletop base calibrated to REASSEMBLE.

Do not modify this file. Use `compile_franka_world()` and `FrankaArmController`
from `/workspace/env.py` to build your NIST Round Peg #4 assembly environment.
"""

from pathlib import Path
import tempfile
import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FRANKA_DIR = ASSETS_DIR / "franka_panda"
PANDA_XML_PATH = FRANKA_DIR / "panda_reassemble.xml"

# Franka Panda arm + parallel-jaw finger joints.
FRANKA_ARM_JOINTS = [
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
]
FRANKA_FINGER_JOINTS = [
    "finger_joint1",
    "finger_joint2",
]
FRANKA_ALL_JOINTS = FRANKA_ARM_JOINTS + FRANKA_FINGER_JOINTS

# Ready pose over the tabletop workspace (matches REASSEMBLE neutral approach posture).
FRANKA_HOME_QPOS = np.array(
    [0.0, -0.35, 0.0, -2.20, 0.0, 1.85, 0.785, 0.04, 0.04],
    dtype=np.float64,
)

# 16 substeps * 0.002s = 0.032s (~30 Hz, matching REASSEMBLE recording rate).
FRAME_SKIP = 16
GRIPPER_MAX_POS = 0.04


def build_franka_xml(
    worldbody_extra_xml: str,
    asset_extra_xml: str = "",
    default_extra_xml: str = "",
    contact_extra_xml: str = "",
) -> str:
    """Wrap custom world XML inside the REASSEMBLE-calibrated Franka Panda tabletop scene.

    The provided scene already includes:
      - Tabletop surface at z = 0.0 spanning x in [-0.20, 1.10], y in [-0.75, 0.75]
      - Calibrated Franka Emika Panda arm at the origin with the 70.6 mm F/T sensor spacer
        so the `tcp` site matches REASSEMBLE's `observation.state.ee_pose` to < 1 mm
      - 8 position actuators (`actuator1`..`actuator7` for arm, `actuator8` for coupled fingers)
      - Cameras: `overview`, `topview`, `side`, and egocentric `wrist_cam`
    """
    base_xml = PANDA_XML_PATH.read_text()

    scene_world = f"""
    <light pos="0.5 0.0 1.4" dir="0 0 -1" directional="true" diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/>
    <light pos="1.2 0.8 1.0" dir="-0.6 -0.4 -0.7" directional="true" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <camera name="overview" pos="1.35 0.55 0.65" xyaxes="-0.40 0.92 0 -0.38 -0.17 0.91" fovy="45"/>
    <camera name="topview" pos="0.55 0.0 1.15" xyaxes="0 -1 0 1 0 0" fovy="52"/>
    <camera name="side" pos="0.55 1.10 0.45" xyaxes="-1 0 0 0 -0.36 0.93" fovy="45"/>
    <geom name="table" type="box" pos="0.45 0.0 -0.025" size="0.65 0.75 0.025"
          rgba="0.75 0.76 0.78 1" friction="0.8 0.01 0.001"/>
    {worldbody_extra_xml}
"""

    if default_extra_xml.strip():
        base_xml = base_xml.replace("</default>\n\n  <asset>", f"{default_extra_xml}\n  </default>\n\n  <asset>")
    skybox_xml = '    <texture type="skybox" builtin="gradient" rgb1="0.22 0.24 0.27" rgb2="0.12 0.13 0.15" width="32" height="32"/>\n'
    base_xml = base_xml.replace("</asset>", f"{skybox_xml}{asset_extra_xml}\n  </asset>")
    base_xml = base_xml.replace("</worldbody>", f"{scene_world}\n  </worldbody>")
    if contact_extra_xml.strip():
        base_xml = base_xml.replace("</contact>", f"{contact_extra_xml}\n  </contact>")

    return base_xml


def compile_franka_world(
    worldbody_extra_xml: str,
    asset_extra_xml: str = "",
    default_extra_xml: str = "",
    contact_extra_xml: str = "",
) -> mujoco.MjModel:
    """Compile custom world XML combined with the provided Franka Panda base."""
    xml_str = build_franka_xml(
        worldbody_extra_xml=worldbody_extra_xml,
        asset_extra_xml=asset_extra_xml,
        default_extra_xml=default_extra_xml,
        contact_extra_xml=contact_extra_xml,
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=FRANKA_DIR, delete=True
    ) as f:
        f.write(xml_str)
        f.flush()
        return mujoco.MjModel.from_xml_path(f.name)


class FrankaArmController:
    """7-DoF joint-position + parallel-jaw gripper controller for the Franka Panda."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self._arm_jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in FRANKA_ARM_JOINTS
        ]
        self._finger_jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in FRANKA_FINGER_JOINTS
        ]
        self._arm_qadrs = [int(model.jnt_qposadr[j]) for j in self._arm_jids]
        self._arm_dadrs = [int(model.jnt_dofadr[j]) for j in self._arm_jids]
        self._finger_qadrs = [int(model.jnt_qposadr[j]) for j in self._finger_jids]
        self._finger_dadrs = [int(model.jnt_dofadr[j]) for j in self._finger_jids]
        self._tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

    def reset_arm(
        self,
        init_qpos: np.ndarray | None = None,
        init_gripper: float = GRIPPER_MAX_POS,
    ) -> None:
        """Set the Franka arm joints and fingers to an initial configuration."""
        q_arm = (
            np.asarray(init_qpos, dtype=np.float64)
            if init_qpos is not None
            else FRANKA_HOME_QPOS[:7].copy()
        )
        assert q_arm.shape == (7,), f"Expected 7 arm joints, got {q_arm.shape}"
        g = float(np.clip(init_gripper, 0.0, GRIPPER_MAX_POS))

        for i in range(7):
            self.data.qpos[self._arm_qadrs[i]] = q_arm[i]
            self.data.qvel[self._arm_dadrs[i]] = 0.0
            self.data.ctrl[i] = q_arm[i]
        for i in range(2):
            self.data.qpos[self._finger_qadrs[i]] = g
            self.data.qvel[self._finger_dadrs[i]] = 0.0
        self.data.ctrl[7] = (g / GRIPPER_MAX_POS) * 255.0
        mujoco.mj_forward(self.model, self.data)

    def step_action(self, action: np.ndarray) -> None:
        """Apply an 8D action [q1..q7, gripper_target] where gripper_target in [0.0, 0.04]."""
        act = np.asarray(action, dtype=np.float64)
        assert act.shape == (8,), f"Expected 8D action [q1..q7, grip], got {act.shape}"
        self.data.ctrl[:7] = act[:7]
        g = float(np.clip(act[7], 0.0, GRIPPER_MAX_POS))
        self.data.ctrl[7] = (g / GRIPPER_MAX_POS) * 255.0
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)

    def get_joint_pos(self) -> np.ndarray:
        """Return current 7-DoF Franka arm joint angles (rad)."""
        return np.array([self.data.qpos[a] for a in self._arm_qadrs], dtype=np.float64)

    def get_gripper_pos(self) -> np.ndarray:
        """Return current 2-finger positions in [0.0, 0.04] m."""
        return np.array([self.data.qpos[a] for a in self._finger_qadrs], dtype=np.float64)

    def get_tcp_pos(self) -> np.ndarray:
        """Return 3D world position of the fingertip TCP (matches REASSEMBLE ee_pose[:3])."""
        return self.data.site_xpos[self._tcp_sid].copy()
