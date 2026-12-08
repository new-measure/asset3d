# reassemble-round-peg-insert

Build a physically accurate **Franka Panda NIST Round Peg #4 pick-and-insert environment** in MuJoCo, graded **directly against real-robot teleoperation trajectories** from the [REASSEMBLE](https://tuwien-asl.github.io/REASSEMBLE_page/) dataset (TU Wien ASL) — **with no hidden simulator oracle**.

---

## Why This Task Is Different

Unlike the Meta-World baseline tasks (`metaworld-drawer-open`, `metaworld-peg-insert-side`), this task has:
- **Real-world egocentric & external visual references** (`wrist_pick.png`, `wrist_insert.png`, `external_pick.png`, `external_insert.png` extracted directly from `robot-lev/reassemble`).
- **Real Franka Emika Panda arm** (MuJoCo Menagerie model calibrated to REASSEMBLE's 70.6 mm F/T sensor spacer with `< 1 mm` forward-kinematics accuracy).
- **Zero synthetic simulator oracle:** Verification replays **8 real Franka teleoperation episodes** from REASSEMBLE (5 real successful `Pick + Insert` episodes + 3 real labeled failure episodes from `segment.success == False`), plus counterfactual wall-blocking, open-gripper, post-release support, and physics grounding checks.

---

## Grading Checks (9 Checks, All-or-Nothing)

| # | Check | What It Verifies |
| --- | --- | --- |
| 1 | **Physics grounding (anti-cheat)** | Exact Franka actuator/equality counts (`nu == 8`, `neq == 1`), free 6-DoF peg joint, raw `mujoco.mj_step` gravity drop lands cleanly on tabletop. |
| 2 | **Interface & no-op stability** | 22-dim finite obs, `info` contract, peg starts upright at `peg_xy`, hole anchor at `hole_xy`, stays stationary on no-op. |
| 3 | **Real teleop positive episodes (5 layouts)** | Replays 5 real REASSEMBLE `Pick + Insert round peg 4` episodes (`ep2`, `ep5`, `ep9`, `ep15`, `ep19`). Requires `>= 4/5` insertions, real lift, sustained gripper-peg contacts, zero applied forces, and valid `overview` + `wrist_cam` renders. |
| 4 | **Post-release upright support** | After insertion and finger release, 60 no-op steps leave the peg upright and supported inside the hole (`peg_upright >= 0.85`, `success == 1.0`). |
| 5 | **Real teleop missed pick (`ep2 seg 25`)** | Replays a real REASSEMBLE missed grasp (`segment.success == False`): fingers close empty, peg stays undisturbed, `success == 0.0`. |
| 6 | **Real teleop failed insertions (`ep7`, `ep3`)** | Replays 2 real REASSEMBLE failed insertions (`segment.success == False`): peg is picked up and carried to the board, blocked by the board top surface away from the hole (`success == 0.0`). |
| 7 | **Board walls block misaligned insertions (`±X`, `±Y`)** | Shifts `hole_xy` by `±3.5 cm` in X and Y on `ep2` so the real teleop trajectory presses into all 4 sides around the hole — all 4 must be blocked (`success == 0.0`). |
| 8 | **Open gripper cannot lift peg** | Replays `ep2` with gripper forced open (`0.04 m`) — peg cannot be lifted (`max_z < 0.045 m`), `success == 0.0`. |
| 9 | **Random actions fail** | Random joint/gripper actions across 3 seeds never succeed. |

---

## Running This Task

```bash
# Lint the task
harbor lint tasks/reassemble-round-peg-insert

# Verify with the reference solution
harbor run -p tasks/reassemble-round-peg-insert -a oracle -e daytona

# Evaluate an AI coding agent
harbor run -p tasks/reassemble-round-peg-insert \
  -a codex -m openai/gpt-6.2-astra \
  --ak disable_web_search=true \
  -e daytona -o jobs -y
```
