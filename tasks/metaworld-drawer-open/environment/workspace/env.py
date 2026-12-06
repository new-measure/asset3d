"""Drawer-opening manipulation environment built around the Sawyer arm.

Implement `DrawerOpenEnv` according to `/workspace` task instructions.
"""

from typing import Any
import numpy as np


class DrawerOpenEnv:
    """MuJoCo environment where a Sawyer arm opens a tabletop sliding drawer."""

    def __init__(self) -> None:
        raise NotImplementedError("Implement DrawerOpenEnv.__init__ in /workspace/env.py")

    def reset(
        self,
        seed: int | None = None,
        drawer_init_pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset arm and drawer; return (obs_39, info)."""
        raise NotImplementedError("Implement DrawerOpenEnv.reset in /workspace/env.py")

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply 4D action [dx, dy, dz, grab_effort]; return (obs, reward, terminated, truncated, info)."""
        raise NotImplementedError("Implement DrawerOpenEnv.step in /workspace/env.py")

    def render(
        self, camera_name: str = "corner2", width: int = 640, height: int = 480
    ) -> np.ndarray:
        """Render an RGB image (H, W, 3) uint8 from the named camera."""
        raise NotImplementedError("Implement DrawerOpenEnv.render in /workspace/env.py")
