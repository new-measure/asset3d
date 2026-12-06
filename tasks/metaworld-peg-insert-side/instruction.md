# Task: Build a Sawyer Side Peg-Insertion Environment in MuJoCo

A pre-configured Sawyer robot arm + tabletop simulation is provided in `/workspace/sawyer_base.py`. Two visual reference images of the target environment (initial and inserted) are provided at:
- `/workspace/reference/initial.png`
- `/workspace/reference/inserted.png`

Your goal is to build a physically realistic **6-DoF side peg-insertion environment** in `/workspace/env.py` by implementing `PegInsertSideEnv`.

## Purpose & Evaluation Criteria
Your simulation will be evaluated by **behavioral and physical equivalence against a reference manipulation benchmark**:
- Standard closed-loop and blind open-loop manipulation policies must be able to **grasp the free 6-DoF peg off the table, lift and carry it without slipping or tipping, align it horizontally, and insert it into the side hole of the target block** strictly through MuJoCo contact physics.
- Releasing the peg once inserted must leave it physically supported inside the hole cavity (not falling to the table).
- Misaligned insertions (offset laterally or vertically from the hole opening) must be physically blocked by the solid walls surrounding the hole.
- Open-gripper approaches, no-op, random, and missed-grasp trajectories must fail identically to reality.

## Provided Base (Do Not Modify)
- `/workspace/sawyer_base.py` exposes `compile_sawyer_world(...)` and `SawyerArmController`.
- Inspect `/workspace/sawyer_base.py` and the XML assets under `/workspace/assets/` to understand the Sawyer arm's coordinate frame, tabletop surface, gripper geometry, and MuJoCo compiler defaults.

## Interface Contract (`/workspace/env.py`)
Keep your entire implementation self-contained inside `/workspace/env.py` (only `/workspace/env.py` is extracted into the separate verifier sandbox). Implement class `PegInsertSideEnv`:

- Attributes: `self.model` (`mujoco.MjModel`) and `self.data` (`mujoco.MjData`).
- `reset(self, seed: int | None = None, peg_init_pos: np.ndarray | None = None, box_init_pos: np.ndarray | None = None) -> tuple[np.ndarray, dict]`:
  - Resets simulation state (`mj_resetData`).
  - Places the peg at `peg_init_pos` if provided; otherwise samples `peg_init_pos` deterministically from `seed` in `x ∈ [0.0, 0.2]`, `y ∈ [0.5, 0.7]`, `z = 0.02`.
  - Places the target block at `box_init_pos` if provided; otherwise samples `box_init_pos` deterministically from `seed` in `x ∈ [-0.35, -0.25]`, `y ∈ [0.40, 0.70]`, `z = 0.0` (ensuring `||peg_xy - box_xy|| >= 0.10`).
  - Resets the Sawyer hand via `SawyerArmController.reset_hand()`.
  - Returns `(obs, info)`.
- `step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]`:
  - Applies 4D action `[dx, dy, dz, grab_effort]` in `[-1, 1]^4` using `SawyerArmController.step_action(action)`.
  - Returns `(obs, reward, terminated, truncated, info)`.
- `render(self, camera_name: str = "corner2", width: int = 640, height: int = 480) -> np.ndarray`:
  - Returns an RGB `uint8` image of shape `(height, width, 3)`.

## Coordinate Anchors, Observation & Success Contract
- **Peg (free 6-DoF rigid body):**
  - Elongated horizontal bar aligned along the X axis: approximate full dimensions `~0.24m` (X) × `0.03m` (Y) × `0.03m` (Z), mass `~0.1 kg`, resting stably on the tabletop (`z = 0.0`) at `peg_init_pos`.
  - Grasp reference point (`obs[4:7]`): offset `[+0.03, 0.0, +0.01]` in the peg's local frame.
  - Peg nose/head point (used for insertion success): offset `[-0.10, 0.0, 0.0]` in the peg's local frame (the `-X` tip entering the hole).
- **Target Block (static rigid body):**
  - Resting cleanly on the tabletop (`z = 0.0`) centered at `box_init_pos`, approximate outer envelope `~0.20m` (X) × `0.20m` (Y) × `0.20m` (Z).
  - Features a horizontal hole entering from the **`+X` face** centered at `box_init_pos + [+0.096, 0.0, +0.13]` leading inward toward `target_pos = box_init_pos + [+0.03, 0.0, +0.13]`, surrounded by solid collision walls on all sides (bottom, top, `+Y`, `-Y`).
- **`obs`**: `np.ndarray` of shape `(39,)` (`float64`), all values finite:
  - `obs[0:3]`: Sawyer hand TCP position (`controller.get_tcp_pos()`).
  - `obs[3]`: normalized gripper openness in `[0.0, 1.0]` (`controller.get_gripper_openness()`).
  - `obs[4:7]`: current 3D world position of the peg grasp reference point (`peg_center + local [+0.03, 0.0, +0.01]`).
  - `obs[7:11]`: peg orientation quaternion.
  - `obs[11:36]`: remaining observation slots (e.g. previous obs or zero-padded).
  - `obs[36:39]`: 3D insertion target position `target_pos = box_init_pos + [+0.03, 0.0, +0.13]`.
- **`info`** dict must include:
  - `"obj_to_target"`: `float(np.linalg.norm((peg_head_pos - target_pos) * np.array([1.0, 2.0, 2.0])))`.
  - `"success"`: `1.0` if `obj_to_target <= 0.07`, else `0.0`.
- `reward`: finite dense float reward increasing as the gripper grasps, lifts, and inserts the peg toward `target_pos`.
- `terminated`: `False`; `truncated`: `True` once step count reaches `500`.

## Hard Physics Constraints
- No extra actuators beyond the Sawyer gripper (`r_close`, `l_close`) and no extra equality constraints beyond the single `mocap`-to-`hand` weld.
- No non-physical applied forces (`qfrc_applied`, `xfrc_applied`) or scripted `qpos` updates inside `step()`. The peg must move strictly through MuJoCo gravity and contact physics.

## Local Preview Helper
Render preview PNGs of your world at any time using:
```bash
python3 /workspace/render_preview.py --seed 0
```
