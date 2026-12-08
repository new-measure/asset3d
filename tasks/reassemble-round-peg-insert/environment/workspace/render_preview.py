"""Optional preview renderer to visually inspect your Franka Round Peg #4 world."""

import argparse
from pathlib import Path
from PIL import Image

from env import RoundPegInsertEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/previews"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    e = RoundPegInsertEnv()
    obs, info = e.reset(seed=args.seed)
    print("Initial obs[:12]:", obs[:12], "hole:", obs[19:22], "info:", info)

    for cam in ("overview", "wrist_cam", "topview"):
        img = e.render(camera_name=cam, width=640, height=480)
        Image.fromarray(img).save(args.out_dir / f"{cam}.png")
    print(f"Saved preview renders to {args.out_dir}")


if __name__ == "__main__":
    main()
