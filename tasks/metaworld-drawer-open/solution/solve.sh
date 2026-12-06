#!/bin/bash
set -euo pipefail

cat <<'EOF' > /workspace/env.py
"""Reference solution for metaworld-drawer-open built purely from MuJoCo primitives."""

from typing import Any
import mujoco
import numpy as np

import sawyer_base

MAX_PATH_LENGTH = 500
DRAWER_DEFAULT_POS = np.array([0.0, 0.90, 0.0], dtype=np.float64)
HANDLE_OFFSET_FROM_DRAWER = np.array([0.0, -0.17, 0.09], dtype=np.float64)
OPEN_PULL_DIST = 0.19

DRAWER_WORLDBODY_XML = """
    <body name="drawer" pos="0.0 0.90 0.0">
        <!-- Cabinet outer housing resting cleanly on tabletop z = 0 -->
        <body name="cabinet_case" pos="0 0 0.084">
            <!-- Left wall -->
            <geom name="cab_left" type="box" pos="-0.11 0 0" size="0.008 0.10 0.084"
                  rgba="0.62 0.45 0.30 1" contype="1" conaffinity="1"/>
            <!-- Right wall -->
            <geom name="cab_right" type="box" pos="0.11 0 0" size="0.008 0.10 0.084"
                  rgba="0.62 0.45 0.30 1" contype="1" conaffinity="1"/>
            <!-- Back wall -->
            <geom name="cab_back" type="box" pos="0 0.092 -0.008" size="0.102 0.008 0.076"
                  rgba="0.58 0.41 0.27 1" contype="1" conaffinity="1"/>
            <!-- Bottom plate -->
            <geom name="cab_bottom" type="box" pos="0 -0.008 -0.070" size="0.102 0.092 0.014"
                  rgba="0.58 0.41 0.27 1" contype="1" conaffinity="1"/>
            <!-- Top plate -->
            <geom name="cab_top" type="box" pos="0 0 0.076" size="0.102 0.10 0.008"
                  rgba="0.66 0.49 0.33 1" contype="1" conaffinity="1"/>

            <!-- Sliding 1-DoF drawer nested inside cabinet -->
            <body name="drawer_link" pos="0 -0.01 0.006">
                <inertial pos="0 -0.02 0" mass="0.35" diaginertia="0.002 0.002 0.002"/>
                <joint name="drawer_slide" type="slide" axis="0 1 0"
                       limited="true" range="-0.18 0.0" damping="2.0" pos="0 0 0"/>
                <!-- Drawer front panel (world y = 0.89 - 0.082 = 0.808, front face at 0.800) -->
                <geom name="drw_front" type="box" pos="0 -0.082 0.006" size="0.096 0.008 0.052"
                      mass="0.05" rgba="0.78 0.64 0.48 1" contype="1" conaffinity="1"/>
                <!-- Drawer back panel -->
                <geom name="drw_back" type="box" pos="0 0.078 0.006" size="0.096 0.008 0.052"
                      mass="0.05" rgba="0.74 0.60 0.44 1" contype="1" conaffinity="1"/>
                <!-- Drawer left/right/bottom panels (clear of cabinet walls) -->
                <geom name="drw_left" type="box" pos="-0.088 0.0 0.006" size="0.008 0.072 0.052"
                      mass="0.04" rgba="0.74 0.60 0.44 1" contype="1" conaffinity="1"/>
                <geom name="drw_right" type="box" pos="0.088 0.0 0.006" size="0.008 0.072 0.052"
                      mass="0.04" rgba="0.74 0.60 0.44 1" contype="1" conaffinity="1"/>
                <geom name="drw_bottom" type="box" pos="0 0.0 -0.046" size="0.096 0.086 0.008"
                      mass="0.05" rgba="0.72 0.58 0.42 1" contype="1" conaffinity="1"/>

                <!-- U-shaped front handle with clear ~5cm gap behind crossbar -->
                <geom name="handle_left_post" type="capsule" euler="1.5708 0 0"
                      pos="-0.05 -0.12 0.0" size="0.009 0.03" mass="0.04"
                      rgba="0.92 0.92 0.94 1" contype="1" conaffinity="1" condim="4"/>
                <geom name="handle_right_post" type="capsule" euler="1.5708 0 0"
                      pos="0.05 -0.12 0.0" size="0.009 0.03" mass="0.04"
                      rgba="0.92 0.92 0.94 1" contype="1" conaffinity="1" condim="4"/>
                <geom name="handle_bar" type="capsule" euler="0 1.5708 0"
                      pos="0.0 -0.15 0.0" size="0.009 0.05" mass="0.06"
                      rgba="0.92 0.92 0.94 1" contype="1" conaffinity="1" condim="4"/>
                <site name="handle_site" pos="0.0 -0.16 0.0" size="0.01" rgba="1 0.2 0.2 0.8"/>
            </body>
        </body>
    </body>
    <site name="goal_site" pos="0.0 0.54 0.09" size="0.015" rgba="0.1 0.85 0.2 0.7"/>
"""


class DrawerOpenEnv:
    """MuJoCo environment where a Sawyer arm opens a tabletop sliding drawer."""

    def __init__(self) -> None:
        self.model = sawyer_base.compile_sawyer_world(DRAWER_WORLDBODY_XML)
        self.data = mujoco.MjData(self.model)
        self.controller = sawyer_base.SawyerArmController(self.model, self.data)
        self._drawer_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "drawer"
        )
        self._drawer_link_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "drawer_link"
        )
        self._handle_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "handle_site"
        )
        self._goal_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site"
        )
        self._drawer_init_pos = DRAWER_DEFAULT_POS.copy()
        self._target_pos = DRAWER_DEFAULT_POS + np.array([0.0, -0.36, 0.09])
        self._prev_obs18 = np.zeros(18, dtype=np.float64)
        self._step_count = 0

    def _get_handle_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._handle_site_id].copy()

    def _get_curr_obs18(self) -> np.ndarray:
        obs18 = np.zeros(18, dtype=np.float64)
        obs18[0:3] = self.controller.get_tcp_pos()
        obs18[3] = self.controller.get_gripper_openness()
        obs18[4:7] = self._get_handle_pos()
        obs18[7:11] = self.data.xquat[self._drawer_link_id]
        return obs18

    def _get_obs(self) -> np.ndarray:
        curr = self._get_curr_obs18()
        obs = np.concatenate([curr, self._prev_obs18, self._target_pos]).astype(np.float64)
        self._prev_obs18 = curr
        return obs

    def _compute_reward_and_info(self, obs: np.ndarray) -> tuple[float, dict[str, Any]]:
        hand = obs[0:3]
        handle = obs[4:7]
        handle_err = float(np.linalg.norm(handle - self._target_pos))
        hand_err = float(np.linalg.norm(hand - handle))
        reward = float(np.exp(-5.0 * hand_err) + 5.0 * np.exp(-5.0 * handle_err))
        info = {
            "success": float(handle_err <= 0.03),
            "handle_to_target": handle_err,
        }
        return reward, info

    def reset(
        self,
        seed: int | None = None,
        drawer_init_pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)
        if drawer_init_pos is not None:
            pos = np.asarray(drawer_init_pos, dtype=np.float64).copy()
        else:
            rng = np.random.default_rng(seed)
            pos = np.array([rng.uniform(-0.10, 0.10), 0.90, 0.0], dtype=np.float64)

        self._drawer_init_pos = pos
        self.model.body_pos[self._drawer_body_id][:] = pos
        self._target_pos = pos + np.array([0.0, -0.36, 0.09], dtype=np.float64)
        self.model.site_pos[self._goal_site_id][:] = self._target_pos
        mujoco.mj_forward(self.model, self.data)

        self.controller.reset_hand(steps=50)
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
        terminated = False
        truncated = self._step_count >= MAX_PATH_LENGTH
        return obs, reward, terminated, truncated, info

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
