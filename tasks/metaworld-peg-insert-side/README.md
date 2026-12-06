# metaworld-peg-insert-side

Build a physically realistic **6-DoF side peg-insertion environment** in MuJoCo for a Sawyer robot arm.

---

## What the Agent Has to Do

The agent starts with a working Sawyer robot arm on a tabletop (`/workspace/sawyer_base.py`) and two reference pictures showing the target setup:
- `/workspace/reference/initial.png` (peg resting on the table beside the target block)
- `/workspace/reference/inserted.png` (peg grasped, lifted, and inserted horizontally into the side hole)

The agent must write a self-contained `/workspace/env.py` defining a `PegInsertSideEnv` class that:
1. Builds a free 6-DoF rectangular peg and a static target block with a horizontal side tunnel framed by solid walls on all sides, connected to the provided Sawyer tabletop world.
2. Implements the standard simulation API: `reset(seed, peg_init_pos, box_init_pos)`, `step(action)`, and `render()`.
3. Returns a 39-number observation vector (hand position, gripper openness, peg grasp point, peg orientation, and target hole position), a dense reward, `obj_to_target`, and a `success` flag (`obj_to_target <= 0.07`).
4. Uses **real MuJoCo gravity and contact physics only** — no hidden actuators, no extra welds gluing the peg to the hand, no injected forces, and no scripting `qpos` inside `step()`.

The agent runs **offline** (`no-network`) and has no access to Meta-World or the test suite.

---

## How the Solution Is Graded

After the agent finishes, Harbor spins up a **brand-new verifier container** (`verifier.environment_mode = "separate"`) with untouched copies of `sawyer_base.py` and `assets/`, copies **only** `/workspace/env.py` into it, and installs `metaworld==3.1.2` strictly inside the verifier.

The verifier then runs **9 automated tests** comparing the agent's environment against the ground-truth Meta-World `peg-insert-side-v3` environment. All 9 must pass to score `1.0`:

| # | Check | What It Verifies in Plain English |
| --- | --- | --- |
| 1 | **Physics grounding (anti-cheat)** | Only the 2 Sawyer gripper actuators (`nu == 2`) and 1 `mocap`→`hand` weld (`neq == 1`) exist, the peg has a real MuJoCo `free` joint, and dropping the peg from `z = 0.18m` via raw `mujoco.mj_step` (bypassing `step()`) lands and settles cleanly on the tabletop. |
| 2 | **Interface & no-op stability** | Observations and `info` match the contract, initial peg grasp & goal anchors align with the oracle, and doing nothing leaves the peg stationary on the table. |
| 3 | **Expert insertion policy (5 poses)** | Meta-World's real `SawyerPegInsertionSideV3Policy` grasps, lifts, aligns, and inserts the peg across 5 matched `(peg, box)` positions with realistic timing, sustained gripper-to-peg contacts, zero applied forces, and `obs[4:7]` tracking the real free-joint body. |
| 4 | **Blind open-loop replay** | Recording the expert's actions in Meta-World and replaying them blindly (without feedback) still lifts and inserts the peg into the agent's target block. |
| 5 | **Peg stays supported on release** | After insertion, opening the gripper and lifting the arm straight up leaves the peg physically supported inside the hole (`z >= 0.085m`) rather than falling to the table. |
| 6 | **Hole walls block misaligned insertion** | Perturbed policies offset by `+6cm Y`, `-6cm Y`, and `-5cm Z` from the hole center must be physically blocked by the solid walls surrounding the hole (`success == 0.0`), matching the oracle. |
| 7 | **Open gripper cannot lift peg** | Running the expert policy with `grab_effort` forced open (`-1.0`) fails to lift or insert the peg (catches magnetic or fake grasping). |
| 8 | **Random policy fails** | Random actions across 3 seeds fail identically in both oracle and agent environments. |
| 9 | **Missed grasp fails** | Approaching `+10cm` off in Y misses the peg and leaves it undisturbed on the table. |

---

## Known Oracle Caveat

Meta-World's `sawyer_peg_insertion_side.xml` sets `diaginertia="100000 100000 100000"` on the peg (preventing rotation during insertion). An agent that uses the peg's true physical inertia (`~0.0004875`) can experience realistic yaw deflection inside the lightly gripping fingers on grazing wall offsets (`+6cm Y` in Check 6), allowing the peg nose to slide diagonally into the hole even when all surrounding walls are solid. Keep this in mind when interpreting Check 6 or adjusting wall-offset margins.

---

## Files in This Task

- [`instruction.md`](instruction.md) — Exact prompt and coordinate anchors given to the agent.
- [`task.toml`](task.toml) — Sandbox configuration (`separate` verifier, `no-network` agent, artifact extraction of `/workspace/env.py` only).
- `environment/` — Dockerfile, `sawyer_base.py`, Sawyer XML assets, `render_preview.py`, starter `env.py`, and reference images (`initial.png`, `inserted.png`).
- `solution/solve.sh` — Primitive-only reference solution used to verify the task itself.
- `tests/test_outputs.py` & `tests/test.sh` — The 9-check verifier suite and reward scorer.

---

## Running This Task

```bash
# Lint the task
harbor lint tasks/metaworld-peg-insert-side

# Verify the task with the oracle solution
harbor run -p tasks/metaworld-peg-insert-side -a oracle -e daytona

# Evaluate an AI agent
harbor run -p tasks/metaworld-peg-insert-side \
  -a codex -m openai/gpt-6.2-astra \
  --ak disable_web_search=true \
  -e daytona -o jobs -y
```
