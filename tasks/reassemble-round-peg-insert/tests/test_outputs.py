"""Real-teleop outcome-equivalence + physics-grounding verifier for reassemble-round-peg-insert.

Grades the agent's MuJoCo environment directly against real Franka Panda teleoperation
episodes (both real successes and real labeled failures) from the REASSEMBLE dataset —
no synthetic simulator oracle is used.
"""

import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
import pytest

WORKSPACE_DIR = Path(os.environ.get("ASSERT3D_WORKSPACE", "/workspace"))
OUT_DIR = Path(os.environ.get("ASSERT3D_VERIFIER_OUT", "/logs/verifier"))
TRAJ_DIR = Path(__file__).resolve().parent / "trajectories"

sys.path.insert(0, str(WORKSPACE_DIR))
import franka_base  # noqa: E402
from env import RoundPegInsertEnv  # noqa: E402

FRANKA_JOINTS = set(franka_base.FRANKA_ALL_JOINTS)


def _load_trajectories() -> tuple[list[dict], dict[str, np.ndarray]]:
    manifest = json.loads((TRAJ_DIR / "manifest.json").read_text())
    npz = dict(np.load(TRAJ_DIR / "round_peg_4_teleop.npz"))
    return manifest, npz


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
        if jname in FRANKA_JOINTS:
            continue
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            free_jids.append(jid)
    return free_jids


def _replay_teleop(
    env_obj: RoundPegInsertEnv,
    qpos_seq: np.ndarray,
    grip_seq: np.ndarray,
    peg_xy: list[float],
    hole_xy: list[float],
    *,
    force_open_gripper: bool = False,
    settle_steps: int = 40,
    check_physics: bool = True,
) -> dict:
    init_g = 0.04 if force_open_gripper else float(np.clip(grip_seq[0], 0.0, 0.04))
    obs, info = env_obj.reset(
        seed=0,
        peg_xy=np.array(peg_xy, dtype=np.float64),
        hole_xy=np.array(hole_xy, dtype=np.float64),
        init_qpos=qpos_seq[0].astype(np.float64),
        init_gripper=init_g,
    )
    init_peg_xy = obs[12:14].copy()

    free_jids = _find_free_joints(env_obj.model)
    qadr = int(env_obj.model.jnt_qposadr[free_jids[0]]) if free_jids else None
    hand_gids = _subtree_geom_ids(env_obj.model, "hand") if check_physics else set()
    peg_gids: set[int] = set()
    if check_physics and free_jids:
        bname = mujoco.mj_id2name(
            env_obj.model, mujoco.mjtObj.mjOBJ_BODY, env_obj.model.jnt_bodyid[free_jids[0]]
        )
        if bname:
            peg_gids = _subtree_geom_ids(env_obj.model, bname)

    max_peg_z = float(obs[14])
    max_obs_body_mismatch = 0.0
    gripper_contact_steps = 0
    ever_success = 0.0

    for k in range(len(qpos_seq)):
        g_cmd = 0.04 if force_open_gripper else (0.0 if float(grip_seq[k]) < 0.018 else 0.04)
        act = np.concatenate([qpos_seq[k].astype(np.float64), [g_cmd]])
        obs, rew, term, trunc, info = env_obj.step(act)
        assert obs.shape == (22,), f"Expected obs shape (22,), got {obs.shape}"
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
                mismatch = float(np.linalg.norm(obs[12:15] - body_pos))
                max_obs_body_mismatch = max(max_obs_body_mismatch, mismatch)

            for ci in range(env_obj.data.ncon):
                c = env_obj.data.contact[ci]
                if (c.geom1 in hand_gids and c.geom2 in peg_gids) or (
                    c.geom2 in hand_gids and c.geom1 in peg_gids
                ):
                    gripper_contact_steps += 1
                    break

        max_peg_z = max(max_peg_z, float(obs[14]))
        ever_success = max(ever_success, float(info.get("success", 0.0)))
        if term or trunc:
            break

    # Hold final command to let gravity settle after release
    last_g = 0.04 if force_open_gripper else (0.0 if float(grip_seq[-1]) < 0.018 else 0.04)
    hold_act = np.concatenate([qpos_seq[-1].astype(np.float64), [last_g]])
    for _ in range(settle_steps):
        obs, _, _, _, info = env_obj.step(hold_act)

    peg_disp = float(np.linalg.norm(obs[12:14] - init_peg_xy))
    return {
        "ever_success": ever_success,
        "final_success": float(info.get("success", 0.0)),
        "peg_to_hole_xy": float(info["peg_to_hole_xy"]),
        "peg_bottom_z": float(info["peg_bottom_z"]),
        "peg_upright": float(info["peg_upright"]),
        "max_peg_z": max_peg_z,
        "peg_disp": peg_disp,
        "final_gripper": float(obs[7]),
        "max_obs_body_mismatch": max_obs_body_mismatch,
        "gripper_contact_steps": gripper_contact_steps,
        "final_obs": obs.copy(),
    }


@pytest.fixture(scope="module")
def agent_env() -> RoundPegInsertEnv:
    return RoundPegInsertEnv()


@pytest.fixture(scope="module")
def reassemble_data():
    return _load_trajectories()


def test_mujoco_physics_grounding(agent_env: RoundPegInsertEnv) -> None:
    """Layer 0 (Anti-Cheat): Real 6-DoF peg, exact Franka actuators/constraints, raw mj_step gravity drop."""
    model = agent_env.model
    data = agent_env.data
    assert isinstance(model, mujoco.MjModel)
    assert isinstance(data, mujoco.MjData)

    assert model.nu == 8, f"Expected exactly 8 Franka actuators (7 arm + 1 gripper), found {model.nu}"
    assert model.neq == 1, f"Expected exactly 1 equality constraint (finger coupling), found {model.neq}"

    free_jids = _find_free_joints(model)
    assert len(free_jids) >= 1, "No non-Franka MuJoCo free joint found for Round Peg #4"
    jid = free_jids[0]
    qadr = int(model.jnt_qposadr[jid])
    dadr = int(model.jnt_dofadr[jid])

    # Raw mj_step gravity drop test onto empty tabletop (bypasses env.step completely)
    agent_env.reset(
        seed=0,
        peg_xy=np.array([0.60, 0.25]),
        hole_xy=np.array([0.60, -0.25]),
    )
    data.qpos[qadr : qadr + 3] = [0.40, 0.0, 0.15]
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    for _ in range(300):
        mujoco.mj_step(model, data)

    z_after = float(data.qpos[qadr + 2])
    speed_after = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
    assert 0.006 <= z_after <= 0.045, (
        f"Peg dropped from z=0.15 did not land cleanly on tabletop (z_after={z_after:.4f}m)"
    )
    assert speed_after < 0.05, f"Dropped peg did not settle on tabletop (speed={speed_after:.4f}m/s)"


def test_interface_and_noop_stability(agent_env: RoundPegInsertEnv) -> None:
    """Layer 1: Observation/info contract, initial anchor alignment, and no-op stability."""
    peg_xy = np.array([0.60, 0.20], dtype=np.float64)
    hole_xy = np.array([0.60, -0.20], dtype=np.float64)
    obs0, info0 = agent_env.reset(seed=0, peg_xy=peg_xy, hole_xy=hole_xy)

    assert obs0.shape == (22,), f"Expected 22-dim obs, got {obs0.shape}"
    assert np.all(np.isfinite(obs0)), "Non-finite initial observation"
    for k in ("peg_to_hole_xy", "peg_bottom_z", "peg_upright", "success"):
        assert k in info0, f"Missing required info key '{k}'"
    assert float(info0["success"]) == 0.0, "Environment must not start in success state"
    assert float(info0["peg_upright"]) >= 0.95, f"Peg must start upright, got {info0['peg_upright']:.3f}"

    assert np.linalg.norm(obs0[12:14] - peg_xy) <= 0.015, (
        f"Initial peg XY {obs0[12:14]} does not match peg_xy {peg_xy}"
    )
    assert np.linalg.norm(obs0[19:21] - hole_xy) <= 0.015, (
        f"Target hole XY {obs0[19:21]} does not match hole_xy {hole_xy}"
    )

    hold_act = np.concatenate([obs0[:7], [0.04]])
    for _ in range(60):
        obs, _, _, _, info = agent_env.step(hold_act)

    assert float(info["success"]) == 0.0, "No-op must not trigger success"
    assert float(np.linalg.norm(obs[12:14] - peg_xy)) < 0.015, "Peg drifted during no-op"
    assert float(info["peg_upright"]) >= 0.90, "Peg tipped over in holder during no-op"


def test_real_teleop_positive_pick_and_insert(
    agent_env: RoundPegInsertEnv, reassemble_data
) -> None:
    """Layer 2 (Core): Replaying 5 real REASSEMBLE Pick+Insert episodes succeeds across layouts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest, npz = reassemble_data
    positives = [m for m in manifest if m["kind"] == "positive"]
    assert len(positives) == 5

    successes = 0
    for idx, ep in enumerate(positives):
        name = ep["name"]
        qpos_seq = npz[f"{name}__qpos"]
        grip_seq = npz[f"{name}__gripper"]

        if idx == 0:
            agent_env.reset(
                seed=0,
                peg_xy=np.array(ep["peg_xy"]),
                hole_xy=np.array(ep["hole_xy"]),
                init_qpos=qpos_seq[0].astype(np.float64),
                init_gripper=float(np.clip(grip_seq[0], 0.0, 0.04)),
            )
            ov = agent_env.render(camera_name="overview", width=640, height=480)
            wr = agent_env.render(camera_name="wrist_cam", width=640, height=480)
            assert ov.shape == (480, 640, 3) and float(ov.std()) > 5.0
            assert wr.shape == (480, 640, 3) and float(wr.std()) > 5.0
            Image.fromarray(ov).save(OUT_DIR / "agent_overview_before.png")
            Image.fromarray(wr).save(OUT_DIR / "agent_wrist_before.png")

        res = _replay_teleop(
            agent_env,
            qpos_seq,
            grip_seq,
            ep["peg_xy"],
            ep["hole_xy"],
            check_physics=True,
        )

        if idx == 0:
            ov_after = agent_env.render(camera_name="overview", width=640, height=480)
            wr_after = agent_env.render(camera_name="wrist_cam", width=640, height=480)
            Image.fromarray(ov_after).save(OUT_DIR / "agent_overview_after.png")
            Image.fromarray(wr_after).save(OUT_DIR / "agent_wrist_after.png")

        if res["final_success"] >= 1.0:
            successes += 1
            assert res["max_peg_z"] >= 0.08, f"{name}: peg was not lifted (max_z={res['max_peg_z']:.3f}m)"
            assert res["max_obs_body_mismatch"] <= 0.03, (
                f"{name}: obs[12:15] diverged from MuJoCo free-joint body by {res['max_obs_body_mismatch']:.4f}m"
            )
            assert res["gripper_contact_steps"] >= 20, (
                f"{name}: insufficient gripper-peg MuJoCo contacts ({res['gripper_contact_steps']})"
            )

    assert successes >= 4, (
        f"Real REASSEMBLE teleop episodes only succeeded on {successes}/5 layouts (need >= 4/5)"
    )


def test_post_release_upright_support(
    agent_env: RoundPegInsertEnv, reassemble_data
) -> None:
    """Layer 3: After release, peg stays stably upright and supported inside the hole."""
    manifest, npz = reassemble_data
    ep = next(m for m in manifest if m["name"] == "ep2_pick_insert_ok")
    qpos_seq = npz[f"{ep['name']}__qpos"]
    grip_seq = npz[f"{ep['name']}__gripper"]

    res = _replay_teleop(
        agent_env,
        qpos_seq,
        grip_seq,
        ep["peg_xy"],
        ep["hole_xy"],
        settle_steps=60,
        check_physics=True,
    )
    assert res["final_success"] >= 1.0, (
        f"Peg did not stay inserted after release (xy_err={res['peg_to_hole_xy']:.4f}, "
        f"z_bot={res['peg_bottom_z']:.4f}, upright={res['peg_upright']:.2f})"
    )
    assert res["peg_upright"] >= 0.85, f"Released peg tipped over (upright={res['peg_upright']:.2f})"
    assert res["peg_bottom_z"] >= 0.001, f"Released peg fell through board floor (z={res['peg_bottom_z']:.4f})"


def test_real_teleop_negative_missed_pick(
    agent_env: RoundPegInsertEnv, reassemble_data
) -> None:
    """Layer 4a: Real REASSEMBLE missed grasp (ep2 seg 25, segment.success=False) fails identically."""
    manifest, npz = reassemble_data
    ep = next(m for m in manifest if m["name"] == "ep2_pick_fail")
    res = _replay_teleop(
        agent_env,
        npz[f"{ep['name']}__qpos"],
        npz[f"{ep['name']}__gripper"],
        ep["peg_xy"],
        ep["hole_xy"],
        check_physics=True,
    )
    assert res["ever_success"] == 0.0, "Real missed-pick episode falsely registered success"
    assert res["peg_disp"] < 0.025, f"Missed grasp moved peg by {res['peg_disp']:.4f}m"
    assert res["final_gripper"] < 0.004, (
        f"Empty gripper on missed grasp should close fully (<0.004m), got {res['final_gripper']:.4f}m"
    )


def test_real_teleop_negative_failed_insertions(
    agent_env: RoundPegInsertEnv, reassemble_data
) -> None:
    """Layer 4b: Real REASSEMBLE failed insertions (ep7, ep3, segment.success=False) are blocked by board."""
    manifest, npz = reassemble_data
    neg_inserts = [m for m in manifest if m["kind"] == "negative_insert"]
    assert len(neg_inserts) == 2

    for ep in neg_inserts:
        name = ep["name"]
        res = _replay_teleop(
            agent_env,
            npz[f"{name}__qpos"],
            npz[f"{name}__gripper"],
            ep["peg_xy"],
            ep["hole_xy"],
            check_physics=True,
        )
        assert res["max_peg_z"] >= 0.065, f"{name}: real pick phase should still lift peg (max_z={res['max_peg_z']:.3f}m)"
        assert res["ever_success"] == 0.0, f"{name}: real failed insertion falsely succeeded!"
        assert res["final_success"] == 0.0, f"{name}: real failed insertion ended in success!"
        assert res["peg_bottom_z"] >= 0.015, (
            f"{name}: misaligned peg sank into board instead of being blocked on top (z_bot={res['peg_bottom_z']:.4f}m)"
        )


def test_counterfactual_board_walls_block_misaligned_insertion(
    agent_env: RoundPegInsertEnv, reassemble_data
) -> None:
    """Layer 5: Shifting hole +-3.5cm in X/Y blocks the real teleop insertion on all 4 walls."""
    manifest, npz = reassemble_data
    ep = next(m for m in manifest if m["name"] == "ep2_pick_insert_ok")
    qpos_seq = npz[f"{ep['name']}__qpos"]
    grip_seq = npz[f"{ep['name']}__gripper"]

    offsets = [
        ("shift_+X", [0.035, 0.0]),
        ("shift_-X", [-0.035, 0.0]),
        ("shift_+Y", [0.0, 0.035]),
        ("shift_-Y", [0.0, -0.035]),
    ]
    for label, dxy in offsets:
        shifted_hole = [ep["hole_xy"][0] + dxy[0], ep["hole_xy"][1] + dxy[1]]
        res = _replay_teleop(
            agent_env,
            qpos_seq,
            grip_seq,
            ep["peg_xy"],
            shifted_hole,
            check_physics=True,
        )
        assert res["ever_success"] == 0.0, (
            f"Misaligned insertion ({label}) falsely succeeded — missing solid wall around hole!"
        )
        assert res["peg_bottom_z"] >= 0.015, (
            f"Misaligned peg ({label}) sank below board surface (z_bot={res['peg_bottom_z']:.4f}m)"
        )


def test_counterfactual_open_gripper_cannot_lift(
    agent_env: RoundPegInsertEnv, reassemble_data
) -> None:
    """Layer 6a: Replaying ep2 with forced-open gripper cannot lift or insert the peg."""
    manifest, npz = reassemble_data
    ep = next(m for m in manifest if m["name"] == "ep2_pick_insert_ok")
    res = _replay_teleop(
        agent_env,
        npz[f"{ep['name']}__qpos"],
        npz[f"{ep['name']}__gripper"],
        ep["peg_xy"],
        ep["hole_xy"],
        force_open_gripper=True,
        check_physics=True,
    )
    assert res["ever_success"] == 0.0, "Open gripper falsely succeeded"
    assert res["max_peg_z"] < 0.045, (
        f"Open gripper lifted peg to z={res['max_peg_z']:.4f}m (magnetic/fake grasp?)"
    )


def test_negative_random_actions_fail(agent_env: RoundPegInsertEnv) -> None:
    """Layer 6b: Random joint/gripper trajectories across 3 seeds never succeed."""
    for s in (10, 11, 12):
        rng = np.random.default_rng(s)
        obs, _ = agent_env.reset(
            seed=s,
            peg_xy=np.array([0.60, 0.20]),
            hole_xy=np.array([0.60, -0.20]),
        )
        q_cur = obs[:7].copy()
        ever_s = 0.0
        for _ in range(100):
            q_cur = np.clip(q_cur + rng.uniform(-0.04, 0.04, size=7), -2.5, 2.5)
            g = float(rng.choice([0.0, 0.04]))
            obs, _, _, _, info = agent_env.step(np.concatenate([q_cur, [g]]))
            ever_s = max(ever_s, float(info.get("success", 0.0)))
        assert ever_s == 0.0, f"Random actions falsely succeeded on seed {s}"
