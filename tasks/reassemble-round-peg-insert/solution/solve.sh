#!/bin/bash
set -euo pipefail

cat <<'EOF' > /workspace/env.py
"""Reference solution for reassemble-round-peg-insert built purely from MuJoCo primitives."""

from typing import Any
import mujoco
import numpy as np

import franka_base

MAX_PATH_LENGTH = 1200
PEG_RADIUS = 0.008
PEG_HALF_HEIGHT = 0.025
HOLE_FLOOR_Z = 0.004
BOARD_HEIGHT = 0.024
HOLE_RADIUS = 0.011
BOARD_HALF_XY = 0.14


def _build_world_xml() -> str:
    # Solid board around a square/cylindrical slip-fit hole of half-width HOLE_RADIUS (22mm opening for 16mm peg)
    w_outer = (BOARD_HALF_XY - HOLE_RADIUS) / 2.0
    c_outer = HOLE_RADIUS + w_outer
    hz = (BOARD_HEIGHT - HOLE_FLOOR_Z) / 2.0
    cz = HOLE_FLOOR_Z + hz

    # Low open-top peg holder keeping the 50mm cylinder upright without blocking finger grasp around z~0.033m
    holder_r = 0.012
    hw = 0.015
    hc = holder_r + hw

    return f"""
    <!-- Static white 3D-printed peg holder -->
    <body name="peg_holder" pos="0.60 0.20 0.0">
        <geom name="holder_base" type="box" pos="0 0 0.0015" size="0.032 0.032 0.0015"
              rgba="0.90 0.90 0.92 1" contype="1" conaffinity="1" solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="holder_px" type="box" pos="{hc:.5f} 0 0.009" size="{hw:.5f} 0.027 0.007"
              rgba="0.90 0.90 0.92 1" contype="1" conaffinity="1" solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="holder_nx" type="box" pos="{-hc:.5f} 0 0.009" size="{hw:.5f} 0.027 0.007"
              rgba="0.90 0.90 0.92 1" contype="1" conaffinity="1" solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="holder_py" type="box" pos="0 {hc:.5f} 0.009" size="{holder_r:.5f} {hw:.5f} 0.007"
              rgba="0.90 0.90 0.92 1" contype="1" conaffinity="1" solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="holder_ny" type="box" pos="0 {-hc:.5f} 0.009" size="{holder_r:.5f} {hw:.5f} 0.007"
              rgba="0.90 0.90 0.92 1" contype="1" conaffinity="1" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    </body>

    <!-- Static white NIST Assembly Task Board #1 section with vertical 20mm-deep hole -->
    <body name="nist_board" pos="0.60 -0.15 0.0">
        <geom name="board_floor" type="box" pos="0 0 {HOLE_FLOOR_Z / 2.0:.5f}"
              size="{BOARD_HALF_XY:.5f} {BOARD_HALF_XY:.5f} {HOLE_FLOOR_Z / 2.0:.5f}"
              rgba="0.91 0.92 0.93 1" contype="1" conaffinity="1" condim="3"
              solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="board_px" type="box" pos="{c_outer:.5f} 0 {cz:.5f}"
              size="{w_outer:.5f} {BOARD_HALF_XY:.5f} {hz:.5f}"
              rgba="0.94 0.94 0.95 1" contype="1" conaffinity="1" condim="3"
              solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="board_nx" type="box" pos="{-c_outer:.5f} 0 {cz:.5f}"
              size="{w_outer:.5f} {BOARD_HALF_XY:.5f} {hz:.5f}"
              rgba="0.94 0.94 0.95 1" contype="1" conaffinity="1" condim="3"
              solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="board_py" type="box" pos="0 {c_outer:.5f} {cz:.5f}"
              size="{HOLE_RADIUS:.5f} {w_outer:.5f} {hz:.5f}"
              rgba="0.94 0.94 0.95 1" contype="1" conaffinity="1" condim="3"
              solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <geom name="board_ny" type="box" pos="0 {-c_outer:.5f} {cz:.5f}"
              size="{HOLE_RADIUS:.5f} {w_outer:.5f} {hz:.5f}"
              rgba="0.94 0.94 0.95 1" contype="1" conaffinity="1" condim="3"
              solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <site name="hole_target" pos="0 0 {HOLE_FLOOR_Z:.5f}" size="0.004" rgba="0.1 0.85 0.2 0.7"/>
    </body>

    <!-- Free 6-DoF NIST Round Peg #4 (16mm diameter x 50mm tall metal cylinder) -->
    <body name="round_peg_4" pos="0.60 0.20 0.0285">
        <freejoint name="peg_joint"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="1.8e-5 1.8e-5 3.0e-6"/>
        <geom name="peg_geom" type="cylinder" size="{PEG_RADIUS:.5f} {PEG_HALF_HEIGHT:.5f}"
              rgba="0.40 0.43 0.47 1" contype="1" conaffinity="1" condim="4"
              friction="1.4 0.02 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
        <site name="peg_bottom" pos="0 0 {-PEG_HALF_HEIGHT:.5f}" size="0.002" rgba="1 0 0 0"/>
        <site name="peg_top" pos="0 0 {PEG_HALF_HEIGHT:.5f}" size="0.002" rgba="0 0 1 0"/>
    </body>
    """


class RoundPegInsertEnv:
    """Franka Panda NIST Round Peg #4 pick-and-insert environment."""

    def __init__(self) -> None:
        self.model = franka_base.compile_franka_world(_build_world_xml())
        self.data = mujoco.MjData(self.model)
        self.controller = franka_base.FrankaArmController(self.model, self.data)

        self._holder_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "peg_holder")
        self._board_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "nist_board")
        self._peg_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "round_peg_4")
        self._peg_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "peg_joint")
        self._peg_qadr = int(self.model.jnt_qposadr[self._peg_jid])
        self._peg_dadr = int(self.model.jnt_dofadr[self._peg_jid])
        self._bot_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_bottom")
        self._top_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_top")
        self._hole_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "hole_target")

        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None

    def _observe(self) -> tuple[np.ndarray, dict[str, Any]]:
        obs = np.zeros(22, dtype=np.float64)
        obs[0:7] = self.controller.get_joint_pos()
        obs[7:9] = self.controller.get_gripper_pos()
        obs[9:12] = self.controller.get_tcp_pos()
        obs[12:15] = self.data.xpos[self._peg_bid]
        obs[15:19] = self.data.xquat[self._peg_bid]
        obs[19:22] = self.data.site_xpos[self._hole_sid]

        bot = self.data.site_xpos[self._bot_sid]
        top = self.data.site_xpos[self._top_sid]
        hole = self.data.site_xpos[self._hole_sid]

        peg_to_hole_xy = float(np.linalg.norm(bot[:2] - hole[:2]))
        peg_bottom_z = float(bot[2])
        axis_z = (top - bot) / (2.0 * PEG_HALF_HEIGHT)
        peg_upright = float(np.clip(axis_z[2], -1.0, 1.0))
        success = float(
            peg_to_hole_xy <= 0.015 and peg_bottom_z <= 0.012 and peg_upright >= 0.85
        )
        info = {
            "peg_to_hole_xy": peg_to_hole_xy,
            "peg_bottom_z": peg_bottom_z,
            "peg_upright": peg_upright,
            "success": success,
        }
        return obs, info

    def reset(
        self,
        seed: int | None = None,
        peg_xy: np.ndarray | None = None,
        hole_xy: np.ndarray | None = None,
        init_qpos: np.ndarray | None = None,
        init_gripper: float = 0.04,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)

        if peg_xy is not None:
            p_xy = np.asarray(peg_xy, dtype=np.float64).copy()
        else:
            p_xy = np.array([rng.uniform(0.45, 0.68), rng.uniform(-0.40, 0.25)], dtype=np.float64)

        if hole_xy is not None:
            h_xy = np.asarray(hole_xy, dtype=np.float64).copy()
        else:
            for _ in range(1000):
                h_xy = np.array(
                    [rng.uniform(0.25, 0.68), rng.uniform(-0.42, 0.15)], dtype=np.float64
                )
                if np.linalg.norm(p_xy - h_xy) >= 0.25:
                    break

        self.model.body_pos[self._holder_bid][:2] = p_xy
        self.model.body_pos[self._holder_bid][2] = 0.0
        self.model.body_pos[self._board_bid][:2] = h_xy
        self.model.body_pos[self._board_bid][2] = 0.0

        self.data.qpos[self._peg_qadr : self._peg_qadr + 3] = [p_xy[0], p_xy[1], 0.003 + PEG_HALF_HEIGHT + 0.0005]
        self.data.qpos[self._peg_qadr + 3 : self._peg_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._peg_dadr : self._peg_dadr + 6] = 0.0

        self.controller.reset_arm(init_qpos=init_qpos, init_gripper=init_gripper)
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        return self._observe()

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.controller.step_action(action)
        self._step_count += 1
        obs, info = self._observe()

        tcp_to_peg = float(np.linalg.norm(obs[9:12] - obs[12:15]))
        lift = float(np.clip((obs[14] - 0.0285) / 0.08, 0.0, 1.0))
        reward = (
            float(np.exp(-6.0 * tcp_to_peg))
            + lift
            + 4.0 * float(np.exp(-8.0 * info["peg_to_hole_xy"]))
            + 5.0 * info["success"]
        )
        return obs, float(reward), False, self._step_count >= MAX_PATH_LENGTH, info

    def render(
        self, camera_name: str = "overview", width: int = 640, height: int = 480
    ) -> np.ndarray:
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            self.close()
            self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
EOF
