"""Optional preview renderer to visually inspect your Sawyer peg-insertion world."""

import argparse
from pathlib import Path
from PIL import Image

from env import PegInsertSideEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/previews"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    e = PegInsertSideEnv()
    obs, info = e.reset(seed=args.seed)
    print("Initial obs[:7]:", obs[:7], "goal:", obs[36:39], "info:", info)

    for cam in ("corner2", "topview"):
        img = e.render(camera_name=cam, width=640, height=480)
        Image.fromarray(img).save(args.out_dir / f"{cam}.png")
    print(f"Saved preview renders to {args.out_dir}")


if __name__ == "__main__":
    main()
