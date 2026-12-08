# asset3d

**asset3d** is a benchmark for testing whether AI coding agents can build **physically accurate 3D robotics simulations** in [MuJoCo](https://mujoco.org/).

Instead of checking how code looks or relying solely on a visual judge, asset3d tests an agent's simulation by **running real robot policies inside it** and checking whether the physics behaves the same way as a hidden ground-truth simulation (the "oracle").

---

## What the Benchmark Tests

In each task, the AI agent is given:
- A pre-configured robot arm and tabletop scene (so the agent does not have to build the robot itself).
- Explicit coordinate anchors and outer object envelopes, plus reference images showing the target setup.
- A Python interface it must implement (for example, `reset()`, `step()`, and `render()` in `/workspace/env.py`).

The agent is **not** given the hidden reference simulation, its XML files, mechanical design parameters (friction, damping, clearances, collision decomposition), or any internet access (`network_mode = "no-network"`). It has to design the 3D geometry, joints, collisions, friction, damping, and reward/success logic from scratch so the simulation actually works under real contact physics.

---

## How Grading Works (Behavioral Equivalence)

When the agent finishes, its solution is graded automatically inside a **fresh, isolated verifier container** (`verifier.environment_mode = "separate"`):

1. **Only the agent's file is copied over** (`/workspace/env.py`). The verifier uses a pristine copy of the base robot and assets, so the agent cannot tamper with the robot arm, controller, or test setup.
2. **Real robot policies run in both worlds.** The verifier installs or loads the reference oracle *only* during grading and runs the exact same robot controllers in both the reference world and the agent's world.
3. **Both successes and failures must match.** A good simulation must:
   - Let expert policies succeed across randomized poses (including blind open-loop replay of recorded oracle actions, not just closed-loop feedback).
   - Let wrong, random, open-gripper, misaligned, or near-miss actions fail just like they would in reality.
   - Obey real MuJoCo contact physics (checked via physical probes, joint motion, contact checks, zero applied forces, no hidden actuators/welds, and raw `mujoco.mj_step` bypass tests so agents cannot fake movement in Python code).

A task receives a score of **`1.0`** only if **all** checks pass; otherwise it receives **`0.0`**. Detailed per-check breakdowns are saved to `reward.json`.

---

## Current Tasks

| Task | Physics Regime | Checks | Status / Baseline Tier |
| --- | --- | --- | --- |
| [`metaworld-drawer-open`](tasks/metaworld-drawer-open/README.md) | 1-DoF prismatic sliding drawer + cabinet + hookable handle (bidirectional open/close, damping, cavity probes) | 10 | Tier 1 baseline (Meta-World oracle) |
| [`metaworld-peg-insert-side`](tasks/metaworld-peg-insert-side/README.md) | Free 6-DoF peg grasp, carry, and horizontal insertion into a tight-clearance hollow block | 9 | Tier 2 baseline (Meta-World oracle) |
| [`reassemble-round-peg-insert`](tasks/reassemble-round-peg-insert/README.md) | Franka Panda NIST Round Peg #4 vertical pick-and-insert from real wrist/external photos | 9 | Real-to-Sim (REASSEMBLE teleop trajectories, no sim oracle) |

---

## Lessons Learned & Roadmap

Initial runs with **Codex (`openai/gpt-6.2-astra`)** highlighted two key lessons for scaling asset3d:
- **Meta-World tasks make good baseline smoke tests**, but have limits for frontier differentiation: frontier models already handle atomic 1-object tasks well, have pretraining familiarity with classic Meta-World scenes, and Meta-World occasionally relies on non-physical hacks (such as `diaginertia="100000"` on the peg in `peg-insert-side-v3`).
- **Next tier (moving beyond Meta-World):** Keeping this exact Harbor + MuJoCo behavioral-equivalence template (`no-network` agent + `separate` verifier + physics grounding), upcoming tasks will focus on:
  1. **Private custom composite worlds** on Franka Panda / SO-101 (zero pretraining contamination, multi-stage physical interlocks like latch-locked doors/drawers, angled non-axis-aligned mechanisms, conveyors).
  2. **Higher-fidelity open-source oracles** (`robosuite` / `RoboCasa` on Franka Panda).
  3. **Sim-to-Oracle policy transfer** (training a lightweight policy inside the agent's environment and evaluating it in the hidden oracle).

---

## Repository Layout

```text
asset3d/
├── README.md                              # This file
├── tasks/                                 # Benchmark tasks (Harbor format)
│   ├── metaworld-drawer-open/             # 1-DoF tabletop cabinet & sliding drawer (10 checks)
│   │   ├── README.md
│   │   ├── instruction.md
│   │   ├── task.toml
│   │   ├── environment/
│   │   ├── solution/
│   │   └── tests/
│   └── metaworld-peg-insert-side/         # 6-DoF side peg-in-hole insertion (9 checks)
│       ├── README.md
│       ├── instruction.md
│       ├── task.toml
│       ├── environment/
│       ├── solution/
│       └── tests/
└── jobs/                                  # Saved evaluation runs, logs, and renders
```

---

## How to Run

Tasks follow the [Harbor](https://github.com/laude-institute/harbor) task format.

### Lint a task
```bash
harbor lint tasks/metaworld-drawer-open
harbor lint tasks/metaworld-peg-insert-side
```

### Run the reference oracle solution (sanity check)
```bash
harbor run -p tasks/metaworld-drawer-open -a oracle -e daytona
harbor run -p tasks/metaworld-peg-insert-side -a oracle -e daytona
```

### Evaluate an AI coding agent
```bash
harbor run -p tasks/metaworld-peg-insert-side \
  -a codex -m openai/gpt-6.2-astra \
  --ak disable_web_search=true \
  -e daytona -o jobs -y
```

After a run finishes, check-by-check results and side-by-side renders are saved in `jobs/<job-name>/<trial>/verifier/`.
