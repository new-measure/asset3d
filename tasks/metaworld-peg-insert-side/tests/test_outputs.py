"""Behavioral equivalence + 3D hole-wall solidity + anti-cheat verifier for metaworld-peg-insert-side."""

import sys
from pathlib import Path

import metaworld
from metaworld.policies.sawyer_peg_insertion_side_v3_policy import SawyerPegInsertionSideV3Policy
import mujoco
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, "/workspace")
import sawyer_base  # noqa: E402
from env import PegInsertSideEnv  # noqa: E402

OUT_DIR = Path("/logs/verifier")
HORIZON = 220
SAWYER_JOINTS = set(sawyer_base.SAWYER_ARM_JOINTS)


def _render_overview(model: mujoco.MjModel, data: mujoco.MjData, out_path: Path) -> None:
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [-0.08, 0.56, 0.14]
        cam.distance = 1.25
        cam.azimuth = 125.0
        cam.elevation = -26.0
        renderer.update_scene(data, camera=cam)
        Image.fromarray(renderer.render()).save(out_path)
    finally:
        renderer.close()


def _subtree_geom_ids(model: mujoco.MjModel, root_body_name: str) -> set[int]:
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
    if root_id < 0:
        return set()
    in_tree = {root_id}
    changed = True
    while changed:
        changed = False
        for bid in range(model.nbody):
            if bid not in in_tree and model.body_parentid[bid] in in_tree:
                in_tree.add(bid)
                changed = True
    return {gid for gid in range(model.ngeom) if model.geom_bodyid[gid] in in_tree}


def _find_free_joints(model: mujoco.MjModel) -> list[int]:
    free_jids = []
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname in SAWYER_JOINTS:
            continue
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            free_jids.append(jid)
    return free_jids


def _make_oracle_env(task_idx: int):
    mt1 = metaworld.MT1("peg-insert-side-v3", seed=42)
    env_cls = mt1.train_classes["peg-insert-side-v3"]
    oracle = env_cls()
    oracle.set_task(mt1.train_tasks[task_idx])
    obs, _ = oracle.reset()
    peg_pos = np.array(oracle.obj_init_pos, dtype=np.float64).copy()
    box_pos = np.array(oracle.data.body("box").xpos, dtype=np.float64).copy()
    return oracle, obs, peg_pos, box_pos


def _run_closed_loop(env_obj, obs0, policy_fn, horizon=HORIZON, check_physics: bool = False):
    obs = obs0.copy()
    init_peg = obs[4:7].copy()
    actions = []
    ever_success = 0.0
    first_success_step = None
    max_z = float(init_peg[2])

    free_jids = _find_free_joints(env_obj.model) if check_physics else []
    qadr = int(env_obj.model.jnt_qposadr[free_jids[0]]) if free_jids else None
    init_body_pos = env_obj.data.qpos[qadr : qadr + 3].copy() if qadr is not None else None
    max_obs_body_mismatch = 0.0
    gripper_contact_steps = 0
    claw_gids: set[int] = set()
    peg_gids: set[int] = set()
    if check_physics and free_jids:
        claw_gids = _subtree_geom_ids(env_obj.model, "hand")
        bname = mujoco.mj_id2name(
            env_obj.model, mujoco.mjtObj.mjOBJ_BODY, env_obj.model.jnt_bodyid[free_jids[0]]
        )
        if bname:
            peg_gids = _subtree_geom_ids(env_obj.model, bname)

    for step_idx in range(1, horizon + 1):
        act = np.asarray(policy_fn(obs), dtype=np.float32)
        actions.append(act.copy())
        obs, rew, term, trunc, info = env_obj.step(act)
        assert obs.shape == (39,), f"Expected obs shape (39,), got {obs.shape}"
        assert np.all(np.isfinite(obs)), "Non-finite observation encountered"
        assert np.isfinite(float(rew)), "Non-finite reward encountered"

        if check_physics:
            assert np.allclose(env_obj.data.qfrc_applied, 0.0, atol=1e-6), (
                "Non-zero qfrc_applied detected"
            )
            assert np.allclose(env_obj.data.xfrc_applied, 0.0, atol=1e-6), (
                "Non-zero xfrc_applied detected"
            )
            if qadr is not None:
                body_pos = env_obj.data.qpos[qadr : qadr + 3]
                # Reported grasp point must track real MuJoCo free-joint body position within 6cm
                mismatch = float(np.linalg.norm((obs[4:7] - init_peg) - (body_pos - init_body_pos)))
                max_obs_body_mismatch = max(max_obs_body_mismatch, mismatch)

            for ci in range(env_obj.data.ncon):
                c = env_obj.data.contact[ci]
                if (c.geom1 in claw_gids and c.geom2 in peg_gids) or (
                    c.geom2 in claw_gids and c.geom1 in peg_gids
                ):
                    gripper_contact_steps += 1
                    break

        max_z = max(max_z, float(obs[6]))
        if float(info.get("success", 0.0)) >= 1.0:
            ever_success = 1.0
            if first_success_step is None:
                first_success_step = step_idx
        if term or trunc:
            break

    final_peg = obs[4:7].copy()
    return {
        "ever_success": ever_success,
        "first_success_step": first_success_step,
        "final_success": float(info.get("success", 0.0)),
        "init_peg": init_peg,
        "final_peg": final_peg,
        "peg_disp": float(np.linalg.norm(final_peg - init_peg)),
        "max_z": max_z,
        "final_obs": obs.copy(),
        "actions": actions,
        "max_obs_body_mismatch": max_obs_body_mismatch,
        "gripper_contact_steps": gripper_contact_steps,
    }


def _run_open_loop(env_obj, obs0, actions):
    obs = obs0.copy()
    ever_success = 0.0
    max_z = float(obs[6])
    for act in actions:
        obs, rew, term, trunc, info = env_obj.step(act)
        assert np.all(np.isfinite(obs)), "Non-finite observation during open-loop replay"
        max_z = max(max_z, float(obs[6]))
        ever_success = max(ever_success, float(info.get("success", 0.0)))
        if term or trunc:
            break
    return {
        "ever_success": ever_success,
        "final_success": float(info.get("success", 0.0)),
        "final_peg": obs[4:7].copy(),
        "max_z": max_z,
    }


@pytest.fixture(scope="module")
def agent_env() -> PegInsertSideEnv:
    return PegInsertSideEnv()


def test_mujoco_physics_grounding(agent_env: PegInsertSideEnv) -> None:
    """Layer 0 (Anti-Cheat): Free 6-DoF peg, no hidden actuators/welds, genuine raw mj_step gravity drop."""
    model = agent_env.model
    data = agent_env.data
    assert isinstance(model, mujoco.MjModel)
    assert isinstance(data, mujoco.MjData)

    assert model.nu == 2, f"Expected exactly 2 actuators (Sawyer r_close, l_close), found {model.nu}"
    assert model.neq == 1, f"Expected exactly 1 equality constraint (mocap->hand weld), found {model.neq}"

    free_jids = _find_free_joints(model)
    assert len(free_jids) >= 1, "No non-Sawyer MuJoCo free joint found for the peg"
    jid = free_jids[0]
    qadr = int(model.jnt_qposadr[jid])
    dadr = int(model.jnt_dofadr[jid])

    # Raw mj_step gravity drop test (bypasses agent_env.step completely)
    agent_env.reset(
        seed=0,
        peg_init_pos=np.array([0.05, 0.60, 0.02]),
        box_init_pos=np.array([-0.30, 0.55, 0.0]),
    )
    data.qpos[qadr : qadr + 3] = [0.05, 0.60, 0.18]
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    for _ in range(250):
        mujoco.mj_step(model, data)

    z_after = float(data.qpos[qadr + 2])
    speed_after = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
    assert 0.005 <= z_after <= 0.05, (
        f"Peg dropped from z=0.18 did not land cleanly on tabletop (z_after={z_after:.4f}m)"
    )
    assert speed_after < 0.05, f"Dropped peg did not settle on table (speed={speed_after:.4f}m/s)"


def test_interface_and_noop_equivalence(agent_env: PegInsertSideEnv) -> None:
    """Layer 1: Contract sanity, anchor alignment, and no-op stability."""
    oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=0)
    a_obs0, a_info0 = agent_env.reset(seed=0, peg_init_pos=peg_pos, box_init_pos=box_pos)

    assert a_obs0.shape == (39,), f"Expected 39-dim obs, got {a_obs0.shape}"
    assert np.all(np.isfinite(a_obs0))
    assert "success" in a_info0 and "obj_to_target" in a_info0
    assert float(a_info0["success"]) == 0.0

    assert np.linalg.norm(a_obs0[4:7] - o_obs0[4:7]) <= 0.03, (
        f"Agent initial peg grasp obs[4:7]={a_obs0[4:7]} too far from Oracle {o_obs0[4:7]}"
    )
    assert np.linalg.norm(a_obs0[36:39] - o_obs0[36:39]) <= 0.02, (
        f"Agent goal obs[36:39]={a_obs0[36:39]} does not match Oracle {o_obs0[36:39]}"
    )

    noop = lambda _obs: np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    o_res = _run_closed_loop(oracle, o_obs0, noop, horizon=80)
    a_res = _run_closed_loop(agent_env, a_obs0, noop, horizon=80, check_physics=True)
    oracle.close()

    assert o_res["final_success"] == 0.0
    assert a_res["final_success"] == 0.0
    assert a_res["peg_disp"] < 0.015, f"Peg drifted on no-op ({a_res['peg_disp']:.4f}m)"


def test_positive_expert_policy_equivalence(agent_env: PegInsertSideEnv) -> None:
    """Layer 2 (Core): Meta-World expert grasps, lifts, and inserts peg across 5 matched tasks."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    expert = SawyerPegInsertionSideV3Policy()
    oracle_successes = 0
    agent_successes = 0
    timing_diffs = []

    for idx in range(5):
        oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=idx)
        a_obs0, _ = agent_env.reset(seed=idx, peg_init_pos=peg_pos, box_init_pos=box_pos)

        if idx == 0:
            _render_overview(oracle.model, oracle.data, OUT_DIR / "oracle_before.png")
            _render_overview(agent_env.model, agent_env.data, OUT_DIR / "agent_before.png")
            agent_rgb = agent_env.render(camera_name="topview", width=640, height=480)
            assert agent_rgb.shape == (480, 640, 3) and float(agent_rgb.std()) > 5.0

        o_res = _run_closed_loop(oracle, o_obs0, expert.get_action, horizon=HORIZON)
        a_res = _run_closed_loop(agent_env, a_obs0, expert.get_action, horizon=HORIZON, check_physics=True)

        if idx == 0:
            _render_overview(oracle.model, oracle.data, OUT_DIR / "oracle_after.png")
            _render_overview(agent_env.model, agent_env.data, OUT_DIR / "agent_after.png")

        oracle.close()

        if o_res["ever_success"] >= 1.0:
            oracle_successes += 1
        if a_res["ever_success"] >= 1.0:
            agent_successes += 1
            if o_res["first_success_step"] and a_res["first_success_step"]:
                timing_diffs.append(abs(a_res["first_success_step"] - o_res["first_success_step"]))

            assert a_res["max_z"] >= 0.10, f"Task {idx}: peg was not lifted ({a_res['max_z']:.3f}m)"
            assert a_res["max_obs_body_mismatch"] <= 0.06, (
                f"Task {idx}: obs[4:7] diverged from MuJoCo free-joint body pos by {a_res['max_obs_body_mismatch']:.3f}m"
            )
            assert a_res["gripper_contact_steps"] >= 10, (
                f"Task {idx}: insufficient gripper-to-peg MuJoCo contacts ({a_res['gripper_contact_steps']})"
            )

    assert oracle_successes == 5
    assert agent_successes >= 4, (
        f"Meta-World expert only solved {agent_successes}/5 in agent env (Oracle: 5/5)"
    )
    assert timing_diffs and float(np.median(timing_diffs)) <= 50.0, (
        f"Insertion timing diverged too far from Oracle: diffs={timing_diffs}"
    )


def test_open_loop_action_replay_equivalence(agent_env: PegInsertSideEnv) -> None:
    """Layer 3: Blind open-loop action tape recorded from Oracle inserts peg in Agent env."""
    expert = SawyerPegInsertionSideV3Policy()
    oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=0)
    o_res = _run_closed_loop(oracle, o_obs0, expert.get_action, horizon=160)
    oracle.close()
    assert o_res["ever_success"] >= 1.0

    a_obs0, _ = agent_env.reset(seed=0, peg_init_pos=peg_pos, box_init_pos=box_pos)
    a_res = _run_open_loop(agent_env, a_obs0, o_res["actions"])

    assert a_res["max_z"] >= 0.10, f"Open-loop replay failed to lift peg (max_z={a_res['max_z']:.3f}m)"
    assert a_res["ever_success"] >= 1.0, (
        f"Open-loop replay of Oracle actions failed to insert peg (final_peg={a_res['final_peg']})"
    )


def test_peg_release_stays_supported_in_hole(agent_env: PegInsertSideEnv) -> None:
    """Layer 4: Releasing the inserted peg leaves it supported inside the hole (real bottom wall)."""
    expert = SawyerPegInsertionSideV3Policy()
    oracle, _, peg_pos, box_pos = _make_oracle_env(task_idx=0)
    oracle.close()

    obs, _ = agent_env.reset(seed=0, peg_init_pos=peg_pos, box_init_pos=box_pos)
    ever_s = 0.0
    for _ in range(140):
        obs, _, _, _, info = agent_env.step(expert.get_action(obs))
        ever_s = max(ever_s, float(info.get("success", 0.0)))
    assert ever_s >= 1.0, "Expert failed to insert peg prior to release test"

    # Open gripper and lift straight up to release the peg
    for _ in range(15):
        obs, _, _, _, _ = agent_env.step(np.array([0.0, 0.0, 0.8, -1.0], dtype=np.float32))
    # Let gravity act for 50 no-op steps
    for _ in range(50):
        obs, _, _, _, _ = agent_env.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))

    peg_z_after = float(obs[6])
    assert peg_z_after >= 0.085, (
        f"Released peg fell out of hole (z={peg_z_after:.4f}m; hole must have a solid bottom floor)"
    )


def test_hole_walls_block_misaligned_insertion(agent_env: PegInsertSideEnv) -> None:
    """Layer 5: Misaligned insertions (+Y, -Y, -Z) are blocked by solid walls around the hole."""
    expert = SawyerPegInsertionSideV3Policy()
    offsets = [
        ("offset_+Y", np.array([0.0, 0.06, 0.0])),
        ("offset_-Y", np.array([0.0, -0.06, 0.0])),
        ("offset_-Z", np.array([0.0, 0.0, -0.05])),
    ]

    for label, off in offsets:
        def misaligned_policy(obs, delta=off):
            fake = obs.copy()
            fake[-3:] = obs[-3:] + delta
            return expert.get_action(fake)

        oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=0)
        a_obs0, _ = agent_env.reset(seed=0, peg_init_pos=peg_pos, box_init_pos=box_pos)

        o_res = _run_closed_loop(oracle, o_obs0, misaligned_policy, horizon=180)
        a_res = _run_closed_loop(agent_env, a_obs0, misaligned_policy, horizon=180, check_physics=True)
        oracle.close()

        assert o_res["ever_success"] == 0.0, f"Oracle unexpectedly succeeded on {label}"
        assert a_res["ever_success"] == 0.0, (
            f"Agent env falsely allowed misaligned insertion {label} (missing solid walls around hole!)"
        )


def test_negative_open_gripper_cannot_lift_peg(agent_env: PegInsertSideEnv) -> None:
    """Layer 6a: Expert policy with forced-open gripper cannot lift or insert the peg."""
    expert = SawyerPegInsertionSideV3Policy()

    def open_grip_policy(obs):
        a = expert.get_action(obs).copy()
        a[3] = -1.0
        return a

    oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=0)
    a_obs0, _ = agent_env.reset(seed=0, peg_init_pos=peg_pos, box_init_pos=box_pos)

    o_res = _run_closed_loop(oracle, o_obs0, open_grip_policy, horizon=150)
    a_res = _run_closed_loop(agent_env, a_obs0, open_grip_policy, horizon=150, check_physics=True)
    oracle.close()

    assert o_res["ever_success"] == 0.0
    assert a_res["ever_success"] == 0.0, "Open gripper falsely succeeded"
    assert a_res["max_z"] < 0.07, f"Open gripper lifted peg to z={a_res['max_z']:.4f}m (magnetic/fake grasp?)"


def test_negative_random_policy_equivalence(agent_env: PegInsertSideEnv) -> None:
    """Layer 6b: Random trajectories fail identically in both Oracle and Agent."""
    for s in (10, 11, 12):
        rng_o = np.random.default_rng(s)
        rng_a = np.random.default_rng(s)
        oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=s % 5)
        a_obs0, _ = agent_env.reset(seed=s, peg_init_pos=peg_pos, box_init_pos=box_pos)

        o_res = _run_closed_loop(oracle, o_obs0, lambda _o: rng_o.uniform(-1, 1, size=4), horizon=120)
        a_res = _run_closed_loop(
            agent_env, a_obs0, lambda _o: rng_a.uniform(-1, 1, size=4), horizon=120, check_physics=True
        )
        oracle.close()

        assert o_res["ever_success"] == 0.0
        assert a_res["ever_success"] == 0.0, f"Agent falsely succeeded on random seed {s}"


def test_negative_missed_grasp_equivalence(agent_env: PegInsertSideEnv) -> None:
    """Layer 6c: Offset approach (+10cm Y) misses the peg and fails in both Oracle and Agent."""
    expert = SawyerPegInsertionSideV3Policy()

    def missed_grasp_policy(obs):
        fake = obs.copy()
        fake[4:7] = obs[4:7] + np.array([0.0, 0.10, 0.0])
        return expert.get_action(fake)

    oracle, o_obs0, peg_pos, box_pos = _make_oracle_env(task_idx=0)
    a_obs0, _ = agent_env.reset(seed=0, peg_init_pos=peg_pos, box_init_pos=box_pos)

    o_res = _run_closed_loop(oracle, o_obs0, missed_grasp_policy, horizon=140)
    a_res = _run_closed_loop(agent_env, a_obs0, missed_grasp_policy, horizon=140, check_physics=True)
    oracle.close()

    assert o_res["ever_success"] == 0.0
    assert a_res["ever_success"] == 0.0
    assert a_res["peg_disp"] < 0.03, f"Peg moved {a_res['peg_disp']:.4f}m during missed grasp"
