# Task: Build a Sawyer Tabletop Drawer Manipulation Environment in MuJoCo

A pre-configured Sawyer robot arm + tabletop simulation is provided in `/workspace/sawyer_base.py`. Two visual reference images of the target environment (closed and open) are provided at:
- `/workspace/reference/closed.png`
- `/workspace/reference/open.png`

Your goal is to build a physically realistic **tabletop cabinet & sliding drawer environment** in `/workspace/env.py` by implementing `DrawerOpenEnv`.

## Purpose & Evaluation Criteria
Your simulation will be evaluated purely by **behavioral and physical equivalence against a reference manipulation benchmark**:
- Standard closed-loop and blind open-loop manipulation policies must be able to **both open and close** your drawer strictly through MuJoCo contact physics, with realistic timing, intermediate partial-pull damping, and genuine 1-DoF prismatic motion.
- Failing, random, near-miss, and wrong-direction trajectories must fail identically to reality.
- The cabinet housing must be physically solid, and the sliding drawer must be a real open-top hollow container with a bottom floor.

## Provided Base (Do Not Modify)
- `/workspace/sawyer_base.py` exposes `compile_sawyer_world(...)` and `SawyerArmController`.
- Inspect `/workspace/sawyer_base.py` and the XML assets under `/workspace/assets/` to understand the Sawyer arm's coordinate frame, tabletop surface, gripper geometry, and MuJoCo compiler defaults.

## Interface Contract (`/workspace/env.py`)
Keep your entire implementation self-contained inside `/workspace/env.py` (only `/workspace/env.py` is extracted into the separate verifier sandbox). Implement class `DrawerOpenEnv`:

- Attributes: `self.model` (`mujoco.MjModel`) and `self.data` (`mujoco.MjData`).
- `reset(self, seed: int | None = None, drawer_init_pos: np.ndarray | None = None) -> tuple[np.ndarray, dict]`:
  - Resets simulation state (`mj_resetData`).
  - Places the cabinet/drawer assembly at `drawer_init_pos` if provided; otherwise samples `x_init ~ Uniform(-0.10, 0.10)` deterministically from `seed` with `drawer_init_pos = [x_init, 0.90, 0.0]`.
  - Resets the Sawyer hand via `SawyerArmController.reset_hand()`.
  - Returns `(obs, info)`.
- `step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]`:
  - Applies 4D action `[dx, dy, dz, grab_effort]` in `[-1, 1]^4` using `SawyerArmController.step_action(action)`.
  - Returns `(obs, reward, terminated, truncated, info)`.
- `render(self, camera_name: str = "corner2", width: int = 640, height: int = 480) -> np.ndarray`:
  - Returns an RGB `uint8` image of shape `(height, width, 3)`.

## Observation & Success Contract
- `obs`: `np.ndarray` of shape `(39,)` (`float64`), all values finite:
  - `obs[0:3]`: Sawyer hand TCP position (`controller.get_tcp_pos()`).
  - `obs[3]`: normalized gripper openness in `[0.0, 1.0]` (`controller.get_gripper_openness()`).
  - `obs[4:7]`: current 3D world position of the drawer handle center. When closed, the handle center must start at `drawer_init_pos + [0.0, -0.17, 0.09]` (within `±0.03m`).
  - `obs[7:11]`: drawer body quaternion `[w, x, y, z]`.
  - `obs[11:36]`: remaining observation slots (e.g. previous state or zero-padded).
  - `obs[36:39]`: 3D target open handle position `target_pos = drawer_init_pos + [0.0, -0.36, 0.09]`.
- Approximate outer cabinet envelope centered at `drawer_init_pos`: `~0.22m` wide (X) × `~0.20m` deep (Y) × `~0.17m` tall (Z), resting on the tabletop (`z = 0.0`).
- `info` dict must include:
  - `"success"`: `1.0` if `np.linalg.norm(handle_pos - target_pos) <= 0.03`, else `0.0`.
  - `"handle_to_target"`: `float(np.linalg.norm(handle_pos - target_pos))`.
- `reward`: finite dense float reward increasing as the hand approaches the handle and opens the drawer toward `target_pos`.
- `terminated`: `False`; `truncated`: `True` once step count reaches `500`.

## Hard Physics Constraints
- No extra actuators beyond the Sawyer gripper (`r_close`, `l_close`).
- No non-physical applied forces (`qfrc_applied`, `xfrc_applied`) or scripted `qpos` updates inside `step()`. The drawer must move strictly through MuJoCo contact physics.

## Local Preview Helper
Render preview PNGs of your world at any time using:
```bash
python3 /workspace/render_preview.py --seed 0
```
