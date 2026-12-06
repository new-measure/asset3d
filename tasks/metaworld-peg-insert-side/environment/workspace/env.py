"""Side peg-insertion manipulation environment built around the Sawyer arm.

Implement `PegInsertSideEnv` according to `/workspace` task instructions.
"""

from typing import Any
import numpy as np


class PegInsertSideEnv:
    """MuJoCo environment where a Sawyer arm picks up a 6-DoF peg and inserts it into a block hole."""

    def __init__(self) -> None:
        raise NotImplementedError("Implement PegInsertSideEnv.__init__ in /workspace/env.py")

    def reset(
        self,
        seed: int | None = None,
        peg_init_pos: np.ndarray | None = None,
        box_init_pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset arm, peg, and target block; return (obs_39, info)."""
        raise NotImplementedError("Implement PegInsertSideEnv.reset in /workspace/env.py")

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply 4D action [dx, dy, dz, grab_effort]; return (obs, reward, terminated, truncated, info)."""
        raise NotImplementedError("Implement PegInsertSideEnv.step in /workspace/env.py")

    def render(
        self, camera_name: str = "corner2", width: int = 640, height: int = 480
    ) -> np.ndarray:
        """Render an RGB image (H, W, 3) uint8 from the named camera."""
        raise NotImplementedError("Implement PegInsertSideEnv.render in /workspace/env.py")
