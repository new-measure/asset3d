"""Franka Panda NIST Round Peg #4 vertical insertion environment (REASSEMBLE).

Implement `RoundPegInsertEnv` according to `/workspace` task instructions.
"""

from typing import Any
import numpy as np


class RoundPegInsertEnv:
    """MuJoCo environment where a Franka Panda picks up Round Peg #4 and inserts it into the NIST board."""

    def __init__(self) -> None:
        raise NotImplementedError("Implement RoundPegInsertEnv.__init__ in /workspace/env.py")

    def reset(
        self,
        seed: int | None = None,
        peg_xy: np.ndarray | None = None,
        hole_xy: np.ndarray | None = None,
        init_qpos: np.ndarray | None = None,
        init_gripper: float = 0.04,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset Franka arm, peg holder, NIST board hole, and free peg; return (obs_22, info)."""
        raise NotImplementedError("Implement RoundPegInsertEnv.reset in /workspace/env.py")

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply 8D action [q1..q7, gripper_target]; return (obs, reward, terminated, truncated, info)."""
        raise NotImplementedError("Implement RoundPegInsertEnv.step in /workspace/env.py")

    def render(
        self, camera_name: str = "overview", width: int = 640, height: int = 480
    ) -> np.ndarray:
        """Render an RGB image (H, W, 3) uint8 from the named camera."""
        raise NotImplementedError("Implement RoundPegInsertEnv.render in /workspace/env.py")
