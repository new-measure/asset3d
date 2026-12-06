#!/bin/bash
set -euo pipefail

cat <<'EOF' > /workspace/env.py
"""Reference solution for metaworld-peg-insert-side built purely from MuJoCo primitives."""

from typing import Any
import mujoco
import numpy as np

import sawyer_base

MAX_PATH_LENGTH = 500
TARGET_RADIUS = 0.07

PEG_WORLDBODY_XML = """
    <!-- Free 6-DoF horizontal peg aligned along X -->
    <body name="peg" pos="0.0 0.60 0.03">
        <inertial pos="0 0 0" mass="0.1" diaginertia="100000 100000 100000"/>
        <joint name="peg_free" type="free" limited="false" damping="0.005"/>
        <geom name="peg_geom" type="box" size="0.12 0.015 0.015"
              rgba="0.25 0.85 0.25 1" contype="1" conaffinity="1" condim="4"
              friction="1.0 0.005 0.0001"/>
        <site name="pegHead" pos="-0.10 0.0 0.0" size="0.006" rgba="0.9 0.1 0.1 1"/>
        <site name="pegEnd" pos="0.10 0.0 0.0" size="0.006" rgba="0.1 0.1 0.9 1"/>
        <site name="pegGrasp" pos="0.03 0.0 0.01" size="0.006" rgba="0.9 0.9 0.1 1"/>
    </body>

    <!-- Static target block with solid walls framing a 6cm x 6cm side tunnel entering from +X -->
    <body name="box" pos="-0.30 0.60 0.0">
        <!-- Lower solid section below hole (z in [0.00, 0.10]) -->
        <geom name="blk_bottom" type="box" pos="0.0 0.0 0.05" size="0.096 0.09 0.05"
              rgba="0.65 0.48 0.32 1" contype="1" conaffinity="1" condim="3"
              solimp="0.99 0.99 0.01" solref="0.01 1"/>
        <!-- Upper solid section above hole (z in [0.16, 0.20]) -->
        <geom name="blk_top" type="box" pos="0.0 0.0 0.18" size="0.096 0.09 0.02"
              rgba="0.65 0.48 0.32 1" contype="1" conaffinity="1" condim="3"
              solimp="0.99 0.99 0.01" solref="0.01 1"/>
        <!-- -Y side wall beside hole (y in [-0.09, -0.03], z in [0.10, 0.16]) -->
        <geom name="blk_side_ny" type="box" pos="0.0 -0.06 0.13" size="0.096 0.03 0.03"
              rgba="0.60 0.44 0.29 1" contype="1" conaffinity="1" condim="3"
              solimp="0.99 0.99 0.01" solref="0.01 1"/>
        <!-- +Y side wall beside hole (y in [0.03, 0.09], z in [0.10, 0.16]) -->
        <geom name="blk_side_py" type="box" pos="0.0 0.06 0.13" size="0.096 0.03 0.03"
              rgba="0.60 0.44 0.29 1" contype="1" conaffinity="1" condim="3"
              solimp="0.99 0.99 0.01" solref="0.01 1"/>
        <!-- Outer decorative/structural side caps -->
        <geom name="blk_cap_py" type="box" pos="0.0 0.095 0.10" size="0.10 0.005 0.10"
              rgba="0.55 0.39 0.25 1" contype="1" conaffinity="1" condim="3"/>
        <geom name="blk_cap_ny" type="box" pos="0.0 -0.095 0.10" size="0.10 0.005 0.10"
              rgba="0.55 0.39 0.25 1" contype="1" conaffinity="1" condim="3"/>
        <site name="hole" pos="0.096 0.0 0.13" size="0.008" rgba="0.1 0.85 0.2 0.8"/>
    </body>
    <site name="goal" pos="-0.27 0.60 0.13" size="0.012" rgba="0.1 0.85 0.2 0.7"/>
"""


class PegInsertSideEnv:
    """MuJoCo environment where a Sawyer arm picks up a 6-DoF peg and inserts it into a block hole."""

    def __init__(self) -> None:
        self.model = sawyer_base.compile_sawyer_world(PEG_WORLDBODY_XML)
        self.data = mujoco.MjData(self.model)
        self.controller = sawyer_base.SawyerArmController(self.model, self.data)

        self._peg_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self._peg_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "peg_free")
        self._peg_qadr = int(self.model.jnt_qposadr[self._peg_joint_id])
        self._peg_dadr = int(self.model.jnt_dofadr[self._peg_joint_id])
        self._peg_grasp_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pegGrasp")
        self._peg_head_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pegHead")
        self._box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self._goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")

        self._target_pos = np.array([-0.27, 0.60, 0.13], dtype=np.float64)
        self._prev_obs18 = np.zeros(18, dtype=np.float64)
        self._step_count = 0

    def _get_curr_obs18(self) -> np.ndarray:
        obs18 = np.zeros(18, dtype=np.float64)
        obs18[0:3] = self.controller.get_tcp_pos()
        obs18[3] = self.controller.get_gripper_openness()
        obs18[4:7] = self.data.site_xpos[self._peg_grasp_site]
        obs18[7:11] = self.data.xquat[self._peg_body_id]
        return obs18

    def _get_obs(self) -> np.ndarray:
        curr = self._get_curr_obs18()
        obs = np.concatenate([curr, self._prev_obs18, self._target_pos]).astype(np.float64)
        self._prev_obs18 = curr
        return obs

    def _compute_reward_and_info(self, obs: np.ndarray) -> tuple[float, dict[str, Any]]:
        hand = obs[0:3]
        peg_grasp = obs[4:7]
        peg_head = self.data.site_xpos[self._peg_head_site]
        scale = np.array([1.0, 2.0, 2.0])
        obj_to_target = float(np.linalg.norm((peg_head - self._target_pos) * scale))
        hand_to_peg = float(np.linalg.norm(hand - peg_grasp))
        reward = float(np.exp(-5.0 * hand_to_peg) + 5.0 * np.exp(-5.0 * obj_to_target))
        if obj_to_target <= TARGET_RADIUS:
            reward = 10.0
        info = {
            "success": float(obj_to_target <= TARGET_RADIUS),
            "obj_to_target": obj_to_target,
        }
        return reward, info

    def reset(
        self,
        seed: int | None = None,
        peg_init_pos: np.ndarray | None = None,
        box_init_pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)

        if peg_init_pos is not None and box_init_pos is not None:
            p_pos = np.asarray(peg_init_pos, dtype=np.float64).copy()
            b_pos = np.asarray(box_init_pos, dtype=np.float64).copy()
        else:
            for _ in range(1000):
                p_pos = (
                    np.asarray(peg_init_pos, dtype=np.float64).copy()
                    if peg_init_pos is not None
                    else np.array([rng.uniform(0.0, 0.2), rng.uniform(0.5, 0.7), 0.02])
                )
                b_pos = (
                    np.asarray(box_init_pos, dtype=np.float64).copy()
                    if box_init_pos is not None
                    else np.array([rng.uniform(-0.35, -0.25), rng.uniform(0.4, 0.7), 0.0])
                )
                if np.linalg.norm(p_pos[:2] - b_pos[:2]) >= 0.10:
                    break

        self.model.body_pos[self._box_body_id][:] = b_pos
        self._target_pos = b_pos + np.array([0.03, 0.0, 0.13], dtype=np.float64)
        self.model.site_pos[self._goal_site_id][:] = self._target_pos

        self.data.qpos[self._peg_qadr : self._peg_qadr + 3] = p_pos
        self.data.qpos[self._peg_qadr + 3 : self._peg_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._peg_dadr : self._peg_dadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.controller.reset_hand(steps=50)
        # Re-anchor peg cleanly after hand reset settling
        self.data.qpos[self._peg_qadr : self._peg_qadr + 3] = p_pos
        self.data.qpos[self._peg_qadr + 3 : self._peg_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._peg_dadr : self._peg_dadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._prev_obs18 = self._get_curr_obs18()
        obs = self._get_obs()
        _, info = self._compute_reward_and_info(obs)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.controller.step_action(action)
        self._step_count += 1
        obs = self._get_obs()
        reward, info = self._compute_reward_and_info(obs)
        return obs, reward, False, self._step_count >= MAX_PATH_LENGTH, info

    def render(
        self, camera_name: str = "corner2", width: int = 640, height: int = 480
    ) -> np.ndarray:
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        try:
            renderer.update_scene(self.data, camera=camera_name)
            return renderer.render().copy()
        finally:
            renderer.close()
EOF
