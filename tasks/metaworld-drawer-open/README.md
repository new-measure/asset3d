# metaworld-drawer-open

Build a physically realistic **tabletop cabinet and sliding drawer** in MuJoCo for a Sawyer robot arm.

---

## What the Agent Has to Do

The agent starts with a working Sawyer robot arm on a tabletop (`/workspace/sawyer_base.py`) and two reference pictures showing the target cabinet and drawer:
- `/workspace/reference/closed.png` (drawer closed)
- `/workspace/reference/open.png` (drawer open)

The agent must write a self-contained `/workspace/env.py` defining a `DrawerOpenEnv` class that:
1. Builds the 3D cabinet and sliding drawer in MuJoCo and connects them to the provided Sawyer tabletop world.
2. Implements the standard simulation API: `reset()`, `step(action)`, and `render()`.
3. Returns a 39-number observation vector (hand position, gripper openness, drawer handle position, drawer rotation, and target open position), a dense reward, and a `success` flag when the handle reaches the open target.
4. Uses **real contact physics only** — no hidden motors on the drawer, no injected external forces, and no teleporting the drawer in Python code.

The agent runs **offline** (`no-network`) and has no access to Meta-World or the test suite.

---

## How the Solution Is Graded

After the agent finishes, Harbor spins up a **brand-new verifier container** with untouched copies of `sawyer_base.py` and `assets/`, copies **only** `/workspace/env.py` into it, and installs `metaworld==3.1.2` strictly inside the verifier.

The verifier then runs **10 automated tests** comparing the agent's environment against the ground-truth Meta-World `drawer-open-v3` environment. All 10 must pass to score `1.0`:

| # | Check | What It Verifies in Plain English |
| --- | --- | --- |
| 1 | **Physics grounding (anti-cheat)** | Only the 2 Sawyer gripper actuators exist, the drawer has a real limited Y-axis slide joint, and bypassing `step()` to pull directly with raw `mujoco.mj_step` still moves the drawer via contact alone. |
| 2 | **Interface & no-op stability** | Observations and `info` match the contract, the closed handle starts in the right spot, and doing nothing leaves the drawer still (no drifting or false success). |
| 3 | **Expert open policy (5 positions)** | Meta-World's real `SawyerDrawerOpenV3Policy` opens the drawer across different starting positions with realistic timing, real gripper-to-drawer contacts, no applied forces, and straight Y-axis motion. |
| 4 | **Blind open-loop replay** | Recording the expert's actions in Meta-World and replaying them blindly (without feedback) still opens the agent's drawer. |
| 5 | **Open then close (bidirectional)** | Running Meta-World's open policy followed immediately by its close policy (`SawyerDrawerCloseV3Policy`) opens the drawer and pushes it all the way shut again. |
| 6 | **Partial pull & damping** | Pulling the drawer partway in closed-loop (`~4cm`), lifting off the handle, and holding 40 no-op steps leaves it partway open (not marked as success) and smoothly damped to rest instead of snapping shut or flying open. |
| 7 | **Solid cabinet & hollow drawer** | Physical probe tests verify that the cabinet roof is solid, the opened drawer has a real hollow interior (probed adaptively across multiple offsets behind the handle), and the drawer has a solid bottom floor above the table. |
| 8 | **Random policy fails** | Random actions fail to open the drawer, matching the reference environment. |
| 9 | **Missed grasp fails** | Hovering too high above the handle or aiming off to the side fails to pull the drawer. |
| 10 | **Wrong-direction push fails** | Pushing inward (`+Y`) against the closed drawer fails and respects the closed joint stop instead of passing through the cabinet. |

---

## Files in This Task

- [`instruction.md`](instruction.md) — Exact prompt given to the agent.
- [`task.toml`](task.toml) — Sandbox configuration (`separate` verifier, `no-network` agent, artifact extraction of `/workspace/env.py` only).
- `environment/` — Dockerfile, `sawyer_base.py`, Sawyer XML assets, `render_preview.py`, starter `env.py`, and reference images (`closed.png`, `open.png`).
- `solution/solve.sh` — Reference solution used to verify the benchmark itself.
- `tests/test_outputs.py` & `tests/test.sh` — The 10-check verifier suite and reward scorer.

---

## Running This Task

```bash
# Lint the task
harbor lint tasks/metaworld-drawer-open

# Verify the task with the oracle solution
harbor run -p tasks/metaworld-drawer-open -a oracle -e daytona

# Evaluate an AI agent
harbor run -p tasks/metaworld-drawer-open \
  -a codex -m openai/gpt-6.2-astra \
  --ak disable_web_search=true \
  -e daytona -o jobs -y
```
