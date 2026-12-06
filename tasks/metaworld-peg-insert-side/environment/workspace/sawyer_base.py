"""Pre-configured Sawyer robot arm + tabletop base simulation.

Do not modify this file. Use `compile_sawyer_world()` and `SawyerArmController`
from `/workspace/env.py` to build your custom drawer-opening world around the
provided Sawyer arm.
"""

from pathlib import Path
import tempfile
import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SAWYER_XML_DIR = ASSETS_DIR / "sawyer_xyz"

# Standard Sawyer workspace bounds and controller constants.
HAND_INIT_POS = np.array([0.0, 0.6, 0.2], dtype=np.float64)
MOCAP_LOW = np.array([-0.5, 0.40, 0.05], dtype=np.float64)
MOCAP_HIGH = np.array([0.5, 1.0, 0.5], dtype=np.float64)
MOCAP_QUAT = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
ACTION_SCALE = 0.01
FRAME_SKIP = 5

# Standard ready joint configuration for the 7 Sawyer arm joints + 2 gripper slide joints.
SAWYER_HOME_QPOS = np.array(
    [1.889288, -0.575769, -0.976659, 1.641991, 0.94286, 1.043696, 2.292833, 0.0, 0.0],
    dtype=np.float64,
)
SAWYER_ARM_JOINTS = [
    "right_j0",
    "right_j1",
    "right_j2",
    "right_j3",
    "right_j4",
    "right_j5",
    "right_j6",
    "r_close",
    "l_close",
]


def build_sawyer_xml(
    worldbody_extra_xml: str,
    asset_extra_xml: str = "",
    default_extra_xml: str = "",
    contact_extra_xml: str = "",
) -> str:
    """Wrap custom world XML inside the provided Sawyer arm + tabletop scene.

    The provided scene already includes:
      - A tabletop surface at z = 0.0 (centered around x = 0.0, y = 0.6)
      - The Sawyer arm (`base`, `hand`, `leftclaw`, `rightclaw`, `mocap`)
      - Gripper actuators (`r_close`, `l_close`) and mocap-to-hand weld
      - Fixed cameras: `topview`, `corner`, `corner2`, `corner3`, `corner4`
    """
    return f"""<mujoco model="sawyer_custom_world">
    <include file="../scene/basic_scene.xml"/>
    <include file="../objects/assets/xyz_base_dependencies.xml"/>
    {default_extra_xml}
    {asset_extra_xml}
    <worldbody>
        <include file="../objects/assets/xyz_base.xml"/>
        {worldbody_extra_xml}
    </worldbody>
    {contact_extra_xml}
    <actuator>
        <position ctrllimited="true" ctrlrange="-1 1" joint="r_close" kp="400" user="1"/>
        <position ctrllimited="true" ctrlrange="-1 1" joint="l_close" kp="400" user="1"/>
    </actuator>
    <equality>
        <weld body1="mocap" body2="hand" relpose="0 0 0 -1 0 0 0" torquescale="5" solref="0.02 1"/>
    </equality>
</mujoco>
"""


def compile_sawyer_world(
    worldbody_extra_xml: str,
    asset_extra_xml: str = "",
    default_extra_xml: str = "",
    contact_extra_xml: str = "",
) -> mujoco.MjModel:
    """Compile custom world XML combined with the provided Sawyer arm base."""
    SAWYER_XML_DIR.mkdir(parents=True, exist_ok=True)
    xml_str = build_sawyer_xml(
        worldbody_extra_xml=worldbody_extra_xml,
        asset_extra_xml=asset_extra_xml,
        default_extra_xml=default_extra_xml,
        contact_extra_xml=contact_extra_xml,
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".xml", dir=SAWYER_XML_DIR, delete=True
    ) as f:
        f.write(xml_str)
        f.flush()
        return mujoco.MjModel.from_xml_path(f.name)


class SawyerArmController:
    """Mocap XYZ + parallel-jaw gripper controller for the Sawyer arm."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.mocap_id = int(
            model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mocap")]
        )

    def reset_hand(self, steps: int = 50) -> None:
        """Move the Sawyer end-effector to HAND_INIT_POS with open gripper."""
        for idx, jname in enumerate(SAWYER_ARM_JOINTS):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                self.data.qpos[self.model.jnt_qposadr[jid]] = SAWYER_HOME_QPOS[idx]
                self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
        self.data.mocap_pos[self.mocap_id][:] = HAND_INIT_POS
        self.data.mocap_quat[self.mocap_id][:] = MOCAP_QUAT
        mujoco.mj_forward(self.model, self.data)

        for _ in range(steps):
            self.data.mocap_pos[self.mocap_id][:] = HAND_INIT_POS
            self.data.mocap_quat[self.mocap_id][:] = MOCAP_QUAT
            self.data.ctrl[:2] = [-1.0, 1.0]
            for _ in range(FRAME_SKIP):
                mujoco.mj_step(self.model, self.data)

    def step_action(self, action: np.ndarray) -> None:
        """Apply a 4D action [dx, dy, dz, grab_effort] in [-1, 1]^4."""
        act = np.asarray(action, dtype=np.float64)
        assert act.shape == (4,), f"Expected 4D action, got shape {act.shape}"
        act = np.clip(act, -1.0, 1.0)

        new_pos = self.data.mocap_pos[self.mocap_id] + act[:3] * ACTION_SCALE
        new_pos = np.clip(new_pos, MOCAP_LOW, MOCAP_HIGH)
        self.data.mocap_pos[self.mocap_id][:] = new_pos
        self.data.mocap_quat[self.mocap_id][:] = MOCAP_QUAT

        # Gripper actuator: -1.0 = open, +1.0 = closed
        self.data.ctrl[0] = act[3]
        self.data.ctrl[1] = -act[3]
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)

    def get_tcp_pos(self) -> np.ndarray:
        """Return 3D Sawyer end-effector (hand body) position used as obs[0:3]."""
        return self.data.body("hand").xpos.copy()

    def get_fingertip_center(self) -> np.ndarray:
        """Return 3D midpoint of left and right fingertips."""
        right = self.data.site("rightEndEffector").xpos
        left = self.data.site("leftEndEffector").xpos
        return ((right + left) / 2.0).copy()

    def get_gripper_openness(self) -> float:
        """Return normalized gripper finger opening in [0.0, 1.0]."""
        right = self.data.body("rightclaw").xpos
        left = self.data.body("leftclaw").xpos
        return float(np.clip(np.linalg.norm(right - left) / 0.1, 0.0, 1.0))
