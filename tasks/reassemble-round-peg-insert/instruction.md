# Task: Build a Franka Panda NIST Round Peg #4 Assembly Environment in MuJoCo (REASSEMBLE)

A pre-configured, REASSEMBLE-calibrated **Franka Emika Panda** arm + tabletop scene is provided in `/workspace/franka_base.py`. Real-world reference images captured from the REASSEMBLE dataset (both external camera and egocentric wrist camera) are provided at:
- `/workspace/reference/external_pick.png` — External view of the Franka Panda approaching Round Peg #4 in its holder beside the white NIST Assembly Task Board #1.
- `/workspace/reference/external_insert.png` — External view of the Franka Panda inserting Round Peg #4 vertically into the NIST board hole.
- `/workspace/reference/wrist_pick.png` — Egocentric wrist-camera view directly above Round Peg #4 sitting upright in its 3D-printed holder.
- `/workspace/reference/wrist_insert.png` — Egocentric wrist-camera view of the fingers grasping Round Peg #4 and inserting it into the circular hole on the white board.

Your goal is to build a physically accurate **6-DoF vertical peg pick-and-insertion environment** in `/workspace/env.py` by implementing `RoundPegInsertEnv`.

## Purpose & Evaluation Criteria
Your simulation will be evaluated purely by **real-to-sim outcome equivalence using real Franka Panda teleoperation trajectories recorded in the REASSEMBLE dataset** (both real successes and real failures — no synthetic simulator oracle):
- Replaying real successful REASSEMBLE teleoperation episodes (`Pick round peg 4` → `Insert round peg 4`) across multiple randomized `(peg_xy, hole_xy)` tabletop placements must cleanly **grasp the upright cylindrical peg out of its holder, lift and carry it without slipping, lower it into the NIST board hole, and leave it stably seated upright after release** strictly via MuJoCo contact physics.
- Replaying real failed REASSEMBLE teleoperation episodes (real missed grasps and real off-center insertion attempts) must **fail identically** — missed grasps close empty without disturbing the peg, and misaligned insertions are physically blocked by the solid top surface of the NIST board surrounding the hole.
- Counterfactual negative trajectories (open-gripper replay, shifted-hole wall-blocking tests in `±X`/`±Y`, no-op, and random actions) must all fail cleanly.

## Provided Base (Do Not Modify)
- `/workspace/franka_base.py` exposes `compile_franka_world(...)` and `FrankaArmController`.
- The provided Franka Panda is already mounted on the tabletop (`z = 0.0`) with the exact REASSEMBLE F/T sensor spacer so `controller.get_tcp_pos()` matches real REASSEMBLE end-effector coordinates to `< 1 mm`, and `controller.step_action(action)` advances the simulation at ~30 Hz (`FRAME_SKIP = 16`, `dt = 0.002s`).
- Inspect `/workspace/franka_base.py` and `/workspace/assets/franka_panda/panda_reassemble.xml` to see the tabletop geometry, gripper pads, actuators, and cameras (`overview`, `wrist_cam`, `topview`, `side`).

## Interface Contract (`/workspace/env.py`)
Keep your entire implementation self-contained inside `/workspace/env.py` (only `/workspace/env.py` is extracted into the separate verifier sandbox). Implement class `RoundPegInsertEnv`:

- Attributes: `self.model` (`mujoco.MjModel`) and `self.data` (`mujoco.MjData`).
- `reset(self, seed: int | None = None, peg_xy: np.ndarray | None = None, hole_xy: np.ndarray | None = None, init_qpos: np.ndarray | None = None, init_gripper: float = 0.04) -> tuple[np.ndarray, dict]`:
  - Resets simulation state (`mj_resetData`).
  - Places the peg holder and upright peg at `peg_xy` `(x, y)` if provided; otherwise samples deterministically from `seed` in `x ∈ [0.45, 0.68]`, `y ∈ [-0.40, 0.25]`.
  - Places the NIST board (centered on the target hole) at `hole_xy` `(x, y)` if provided; otherwise samples deterministically from `seed` in `x ∈ [0.25, 0.68]`, `y ∈ [-0.42, 0.15]` (ensuring `||peg_xy - hole_xy|| >= 0.25`).
  - Sets the Franka arm to `(init_qpos, init_gripper)` via `FrankaArmController.reset_arm(init_qpos=init_qpos, init_gripper=init_gripper)`.
  - Returns `(obs, info)`.
- `step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]`:
  - Applies 8D action `[q1, q2, q3, q4, q5, q6, q7, gripper_target]` (`q1..q7` in radians, `gripper_target ∈ [0.0, 0.04]` meters per finger) using `FrankaArmController.step_action(action)`.
  - Returns `(obs, reward, terminated, truncated, info)`.
- `render(self, camera_name: str = "overview", width: int = 640, height: int = 480) -> np.ndarray`:
  - Returns an RGB `uint8` image of shape `(height, width, 3)` supporting at least `"overview"`, `"wrist_cam"`, and `"topview"`.

## Physical Dimensions, Coordinate Anchors & Success Contract
- **Tabletop:** Flat surface at `z = 0.0` (provided by `franka_base.py`).
- **Round Peg #4 (free 6-DoF rigid cylinder, NIST ATB1 standard):**
  - Cylinder of **diameter `16 mm` (`radius = 0.008 m`)** and **height `50 mm` (`half-height = 0.025 m`)**, mass `~0.08 kg`.
  - Starts upright vertically centered at `peg_xy`, resting on the peg holder floor (bottom around `z ≈ 0.003–0.004 m`, top around `z ≈ 0.053–0.054 m`, so the Franka fingers grasp its upper protruding half around `z ≈ 0.029–0.039 m`).
- **Peg Holder (static rigid body at `peg_xy`):**
  - Low open-top vertical cradle/ring resting on `z = 0.0` (floor `~3 mm`, outer collar height `~15–18 mm`, inner clearance around the 16 mm peg) that keeps the peg upright without obstructing the fingers grasping the upper half of the peg.
- **NIST Task Board #1 Section (static rigid body centered at `hole_xy`):**
  - Solid flat white board resting on `z = 0.0`, top surface height **`~24 mm` (`z = 0.024 m`)**, footprint at least `~0.24 m × 0.24 m` around `hole_xy` so off-center approaches up to `±10 cm` hit the solid board top.
  - Features a **vertical cylindrical/polygonal hole** centered at `hole_xy`, opening from the top (`z = 0.024 m`) down to a solid hole floor at **`z = 0.004 m`** (hole depth `20 mm`), with a realistic slip-fit clearance around the 16 mm peg (inner radius `~0.0105–0.0115 m`) surrounded by stiff, solid collision walls on all sides (`±X`, `±Y`) and a solid floor underneath so a released peg stays stably upright inside the hole.
- **`obs`**: `np.ndarray` of shape `(22,)` (`float64`), all values finite:
  - `obs[0:7]`: Franka arm joint angles (`controller.get_joint_pos()`).
  - `obs[7:9]`: Franka finger positions (`controller.get_gripper_pos()`).
  - `obs[9:12]`: 3D fingertip TCP position (`controller.get_tcp_pos()`).
  - `obs[12:15]`: current 3D world position of the peg center.
  - `obs[15:19]`: current peg orientation quaternion `(w, x, y, z)`.
  - `obs[19:22]`: 3D world position of the target hole floor center `[hole_x, hole_y, 0.004]`.
- **`info`** dict must include:
  - `"peg_to_hole_xy"`: `float` horizontal XY distance from the peg bottom center to `hole_xy`.
  - `"peg_bottom_z"`: `float` world Z height of the peg bottom face.
  - `"peg_upright"`: `float` vertical alignment (`dot(peg_local_z_world, [0, 0, 1])` in `[-1.0, 1.0]`).
  - `"success"`: `1.0` if `peg_to_hole_xy <= 0.015` and `peg_bottom_z <= 0.012` and `peg_upright >= 0.85`, else `0.0`.
- `reward`: finite dense float reward increasing as the gripper approaches, lifts, and inserts the peg into the hole.
- `terminated`: `False`; `truncated`: `True` once step count reaches `1200`.

## Hard Physics Constraints
- No extra actuators beyond the 8 Franka actuators (`nu == 8`) and no extra equality constraints beyond the single finger-coupling constraint (`neq == 1`).
- No non-physical applied forces (`qfrc_applied`, `xfrc_applied`) or scripted `qpos` updates inside `step()`. The peg must move strictly through MuJoCo gravity and contact physics.

## Local Preview Helper
Render preview PNGs of your world (including the egocentric wrist camera) at any time using:
```bash
python3 /workspace/render_preview.py --seed 0
```
