"""Hard behavioral-equivalence + dynamics + 3D-solidity + anti-cheat verifier for metaworld-drawer-open."""

import sys
from pathlib import Path

import metaworld
from metaworld.policies.sawyer_drawer_close_v3_policy import SawyerDrawerCloseV3Policy
from metaworld.policies.sawyer_drawer_open_v3_policy import SawyerDrawerOpenV3Policy
import mujoco
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, "/workspace")
import sawyer_base  # noqa: E402
from env import DrawerOpenEnv  # noqa: E402

OUT_DIR = Path("/logs/verifier")
HORIZON = 220
SAWYER_JOINTS = set(sawyer_base.SAWYER_ARM_JOINTS)


def _render_overview(model: mujoco.MjModel, data: mujoco.MjData, out_path: Path) -> None:
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.72, 0.14]
        cam.distance = 1.25
        cam.azimuth = 135.0
        cam.elevation = -28.0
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


def _find_drawer_slide_joints(model: mujoco.MjModel) -> list[int]:
    slide_jids = []
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname in SAWYER_JOINTS:
            continue
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE:
            slide_jids.append(jid)
    return slide_jids


def _make_oracle_env(task_idx: int):
    ml1 = metaworld.ML1("drawer-open-v3", seed=42)
    env_cls = ml1.train_classes["drawer-open-v3"]
    oracle = env_cls()
    task = ml1.train_tasks[task_idx]
    oracle.set_task(task)
    obs, info = oracle.reset()
    drawer_init_pos = np.array(oracle.obj_init_pos, dtype=np.float64).copy()
    return oracle, obs, drawer_init_pos


def _move_hand_to(env_obj, obs, target_xyz: np.ndarray, grip: float = 1.0, steps: int = 60):
    for _ in range(steps):
        d = np.clip((target_xyz - obs[:3]) * 6.0, -1.0, 1.0)
        obs, _, _, _, _ = env_obj.step(np.array([d[0], d[1], d[2], grip], dtype=np.float32))
    return obs


def _run_closed_loop(env_obj, obs0, policy_fn, horizon=HORIZON, check_physics: bool = False):
    obs = obs0.copy()
    init_handle = obs[4:7].copy()
    actions = []
    ever_success = 0.0
    first_success_step = None
    max_pull = 0.0
    max_x_dev = 0.0
    max_z_dev = 0.0

    slide_jids = _find_drawer_slide_joints(env_obj.model) if check_physics else []
    qpos0 = env_obj.data.qpos.copy() if check_physics else None
    max_joint_disp = 0.0
    gripper_contact_steps = 0
    claw_gids: set[int] = set()
    drawer_gids: set[int] = set()
    if check_physics and slide_jids:
        claw_gids = _subtree_geom_ids(env_obj.model, "hand")
        for jid in slide_jids:
            bname = mujoco.mj_id2name(
                env_obj.model, mujoco.mjtObj.mjOBJ_BODY, env_obj.model.jnt_bodyid[jid]
            )
            if bname:
                drawer_gids |= _subtree_geom_ids(env_obj.model, bname)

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
            if slide_jids:
                disp = max(
                    abs(
                        float(
                            env_obj.data.qpos[env_obj.model.jnt_qposadr[j]]
                            - qpos0[env_obj.model.jnt_qposadr[j]]
                        )
                    )
                    for j in slide_jids
                )
                max_joint_disp = max(max_joint_disp, disp)

            for ci in range(env_obj.data.ncon):
                c = env_obj.data.contact[ci]
                if (c.geom1 in claw_gids and c.geom2 in drawer_gids) or (
                    c.geom2 in claw_gids and c.geom1 in drawer_gids
                ):
                    gripper_contact_steps += 1
                    break

        h = obs[4:7]
        pull = float(init_handle[1] - h[1])
        max_pull = max(max_pull, pull)
        max_x_dev = max(max_x_dev, abs(float(h[0] - init_handle[0])))
        max_z_dev = max(max_z_dev, abs(float(h[2] - init_handle[2])))
        if float(info.get("success", 0.0)) >= 1.0:
            ever_success = 1.0
            if first_success_step is None:
                first_success_step = step_idx
        if term or trunc:
            break

    final_handle = obs[4:7].copy()
    return {
        "ever_success": ever_success,
        "first_success_step": first_success_step,
        "final_success": float(info.get("success", 0.0)),
        "max_pull": max_pull,
        "final_pull": float(init_handle[1] - final_handle[1]),
        "handle_y_delta": float(final_handle[1] - init_handle[1]),
        "max_x_dev": max_x_dev,
        "max_z_dev": max_z_dev,
        "init_handle": init_handle,
        "final_handle": final_handle,
        "final_obs": obs.copy(),
        "actions": actions,
        "max_joint_disp": max_joint_disp,
        "gripper_contact_steps": gripper_contact_steps,
    }


def _run_open_loop(env_obj, obs0, actions):
    obs = obs0.copy()
    init_handle = obs[4:7].copy()
    ever_success = 0.0
    max_pull = 0.0
    for act in actions:
        obs, rew, term, trunc, info = env_obj.step(act)
        assert np.all(np.isfinite(obs)), "Non-finite observation during open-loop replay"
        pull = float(init_handle[1] - obs[4:7][1])
        max_pull = max(max_pull, pull)
        ever_success = max(ever_success, float(info.get("success", 0.0)))
        if term or trunc:
            break
    final_handle = obs[4:7].copy()
    return {
        "ever_success": ever_success,
        "final_success": float(info.get("success", 0.0)),
        "max_pull": max_pull,
        "final_pull": float(init_handle[1] - final_handle[1]),
        "final_obs": obs.copy(),
    }


@pytest.fixture(scope="module")
def agent_env() -> DrawerOpenEnv:
    return DrawerOpenEnv()


def test_mujoco_physics_grounding(agent_env: DrawerOpenEnv) -> None:
    """Layer 0 (Anti-Cheat): Real MuJoCo slide joint, no hidden actuators, genuine raw mj_step pull."""
    model = agent_env.model
    data = agent_env.data
    assert isinstance(model, mujoco.MjModel), "agent_env.model must be a mujoco.MjModel"
    assert isinstance(data, mujoco.MjData), "agent_env.data must be a mujoco.MjData"

    assert model.nu == 2, (
        f"Expected exactly 2 actuators (Sawyer r_close, l_close), found {model.nu}"
    )

    slide_jids = _find_drawer_slide_joints(model)
    assert len(slide_jids) >= 1, "No non-Sawyer MuJoCo slide joint found for the drawer"

    y_slide_jids = [j for j in slide_jids if abs(float(model.jnt_axis[j][1])) > 0.95]
    assert y_slide_jids, "Drawer slide joint must have axis aligned with Y"

    jid = y_slide_jids[0]
    assert model.jnt_limited[jid] == 1, "Drawer slide joint must be limited"
    lo, hi = model.jnt_range[jid]
    travel = float(hi - lo)
    assert 0.14 <= travel <= 0.35, f"Drawer slide travel expected in [0.14, 0.35]m, got {travel:.3f}m"

    # Drive expert policy up to initial handle engagement, then pull strictly via raw mujoco.mj_step
    expert = SawyerDrawerOpenV3Policy()
    obs, _ = agent_env.reset(seed=0, drawer_init_pos=np.array([0.0, 0.90, 0.0]))
    qadr = int(model.jnt_qposadr[jid])
    mocap_id = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mocap")])

    engaged = False
    for _ in range(90):
        hand = obs[:3]
        handle = obs[4:7] + np.array([0.0, 0.0, -0.02])
        if np.linalg.norm(hand[:2] - handle[:2]) <= 0.06 and abs(hand[2] - handle[2]) <= 0.04:
            engaged = True
            break
        obs, _, _, _, _ = agent_env.step(expert.get_action(obs))
    assert engaged, "Expert policy never engaged behind the drawer handle"

    q_before_raw = float(data.qpos[qadr])
    for _ in range(30):
        new_pos = data.mocap_pos[mocap_id] + np.array([0.0, -sawyer_base.ACTION_SCALE, 0.0])
        data.mocap_pos[mocap_id][:] = np.clip(new_pos, sawyer_base.MOCAP_LOW, sawyer_base.MOCAP_HIGH)
        data.mocap_quat[mocap_id][:] = sawyer_base.MOCAP_QUAT
        data.ctrl[0] = -1.0
        data.ctrl[1] = 1.0
        for _ in range(sawyer_base.FRAME_SKIP):
            mujoco.mj_step(model, data)

    raw_disp = abs(float(data.qpos[qadr]) - q_before_raw)
    assert raw_disp >= 0.05, (
        f"Direct raw mujoco.mj_step pull only moved slide joint by {raw_disp:.4f}m"
    )


def test_interface_and_noop_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 1: Contract sanity, closed handle pose alignment, and no-op stability."""
    oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=0)
    a_obs0, a_info0 = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)

    assert a_obs0.shape == (39,), f"Expected 39-dim obs, got {a_obs0.shape}"
    assert np.all(np.isfinite(a_obs0)), "Non-finite initial obs"
    assert "success" in a_info0, "info must include 'success'"
    assert float(a_info0["success"]) == 0.0, "Drawer should not start in success state"

    assert np.linalg.norm(a_obs0[4:7] - o_obs0[4:7]) <= 0.035, (
        f"Agent closed handle {a_obs0[4:7]} too far from Oracle {o_obs0[4:7]}"
    )

    noop = lambda _obs: np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    o_res = _run_closed_loop(oracle, o_obs0, noop, horizon=80)
    a_res = _run_closed_loop(agent_env, a_obs0, noop, horizon=80, check_physics=True)
    oracle.close()

    assert o_res["final_success"] == 0.0
    assert a_res["final_success"] == 0.0, "Agent env succeeded on no-op"
    assert abs(a_res["final_pull"]) < 0.015, f"Agent drawer drifted on no-op ({a_res['final_pull']:.4f}m)"
    assert a_res["max_joint_disp"] < 0.015, f"Slide joint drifted on no-op ({a_res['max_joint_disp']:.4f}m)"


def test_positive_expert_policy_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 2: Meta-World expert policy succeeds across 5 poses with matching timing & contacts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    expert = SawyerDrawerOpenV3Policy()
    task_indices = [0, 1, 2, 3, 4]

    oracle_successes = 0
    agent_successes = 0
    timing_diffs = []

    for idx in task_indices:
        oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=idx)
        a_obs0, _ = agent_env.reset(seed=idx, drawer_init_pos=drawer_pos)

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

        assert a_res["max_x_dev"] < 0.025, f"Task {idx}: handle deviated in X by {a_res['max_x_dev']:.4f}m"
        assert a_res["max_z_dev"] < 0.025, f"Task {idx}: handle deviated in Z by {a_res['max_z_dev']:.4f}m"
        if a_res["ever_success"] >= 1.0:
            assert a_res["max_joint_disp"] >= 0.14
            assert abs(a_res["max_pull"] - a_res["max_joint_disp"]) <= 0.03
            assert a_res["gripper_contact_steps"] >= 5

    assert oracle_successes == 5
    assert agent_successes >= 4, f"Expert only solved {agent_successes}/5 in agent env (Oracle: 5/5)"
    assert timing_diffs and float(np.median(timing_diffs)) <= 45.0, (
        f"Time-to-success diverged too far from Oracle: step diffs={timing_diffs}"
    )


def test_open_loop_action_replay_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 3: Blind open-loop action tape recorded from Meta-World Oracle opens Agent drawer."""
    expert = SawyerDrawerOpenV3Policy()
    oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=0)
    o_res = _run_closed_loop(oracle, o_obs0, expert.get_action, horizon=160)
    oracle.close()
    assert o_res["ever_success"] >= 1.0

    a_obs0, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)
    a_res = _run_open_loop(agent_env, a_obs0, o_res["actions"])

    assert a_res["max_pull"] >= 0.12, (
        f"Open-loop replay only pulled {a_res['max_pull']:.4f}m (Oracle: {o_res['max_pull']:.4f}m)"
    )
    assert a_res["ever_success"] >= 1.0, "Open-loop replay did not achieve success in agent env"


def test_bidirectional_open_then_close_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 4: Chaining SawyerDrawerOpenV3Policy -> SawyerDrawerCloseV3Policy opens and re-closes drawer."""
    open_pol = SawyerDrawerOpenV3Policy()
    close_pol = SawyerDrawerCloseV3Policy()

    for idx in (0, 1, 2):
        oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=idx)
        a_obs0, _ = agent_env.reset(seed=idx, drawer_init_pos=drawer_pos)
        o_init_h = o_obs0[4:7].copy()
        a_init_h = a_obs0[4:7].copy()

        # Phase 1: Open in both worlds
        o_open = _run_closed_loop(oracle, o_obs0, open_pol.get_action, horizon=130)
        a_open = _run_closed_loop(agent_env, a_obs0, open_pol.get_action, horizon=130, check_physics=True)
        assert o_open["ever_success"] >= 1.0
        assert a_open["ever_success"] >= 1.0, f"Task {idx}: failed to open before close phase"

        # Phase 2: Immediately push closed using Meta-World's close policy
        o_close = _run_closed_loop(oracle, o_open["final_obs"], close_pol.get_action, horizon=130)
        a_close = _run_closed_loop(
            agent_env, a_open["final_obs"], close_pol.get_action, horizon=130, check_physics=True
        )
        oracle.close()

        o_reclose_err = float(np.linalg.norm(o_close["final_handle"] - o_init_h))
        a_reclose_err = float(np.linalg.norm(a_close["final_handle"] - a_init_h))
        assert o_reclose_err < 0.04, f"Oracle sanity check failed re-close ({o_reclose_err:.4f}m)"
        assert a_reclose_err < 0.045, (
            f"Task {idx}: Meta-World close policy failed to close agent drawer "
            f"(final handle {a_close['final_handle']} vs initial {a_init_h}, err={a_reclose_err:.4f}m)"
        )


def test_partial_pull_and_damping_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 5: Closed-loop partial pull stops partway open (success=0) and stays damped at rest."""
    expert = SawyerDrawerOpenV3Policy()
    drawer_pos = np.array([0.0, 0.90, 0.0], dtype=np.float64)

    obs, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)
    init_h = obs[4:7].copy()

    # Pull in closed-loop until the drawer opens ~4cm, then lift off the handle and release
    reached_mid = False
    for _ in range(HORIZON):
        obs, _, _, _, info = agent_env.step(expert.get_action(obs))
        pull = float(init_h[1] - obs[4:7][1])
        if pull >= 0.04:
            reached_mid = True
            break
    assert reached_mid, "Drawer never reached partial pull (0.04m) during closed-loop pull"

    # Lift straight up briefly so the gripper disengages from the handle cleanly
    for _ in range(10):
        obs, _, _, _, info = agent_env.step(np.array([0.0, 0.0, 1.0, -1.0], dtype=np.float32))

    # Hold 40 no-op steps to verify realistic damping (no snapping shut or flying open)
    for _ in range(40):
        obs, _, _, _, info = agent_env.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))

    settled_pull = float(init_h[1] - obs[4:7][1])
    slide_jids = _find_drawer_slide_joints(agent_env.model)
    dof_adr = int(agent_env.model.jnt_dofadr[slide_jids[0]])
    settled_vel = abs(float(agent_env.data.qvel[dof_adr]))

    assert 0.03 <= settled_pull <= 0.155, (
        f"After partial pull + lift + 40 no-op steps, expected drawer partway open in [0.03, 0.155]m, "
        f"got {settled_pull:.4f}m"
    )
    assert float(info.get("success", 0.0)) == 0.0, (
        f"Partial pull ({settled_pull:.4f}m) should not trigger success"
    )
    assert settled_vel < 0.03, f"Drawer did not come to rest under damping (vel={settled_vel:.4f} m/s)"


def test_cabinet_solidity_and_hollow_drawer_cavity(agent_env: DrawerOpenEnv) -> None:
    """Layer 6: Physical probes verify solid cabinet roof AND hollow open-top drawer cavity."""
    drawer_pos = np.array([0.0, 0.90, 0.0], dtype=np.float64)

    # Probe A: Empty table baseline height at (0.0, 0.55)
    obs, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)
    obs_tbl = _move_hand_to(agent_env, obs, np.array([0.0, 0.55, 0.00]), grip=1.0, steps=60)
    table_z = float(obs_tbl[2])

    # Probe B: Cabinet roof solidity at (0.0, 0.90)
    obs, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)
    obs = _move_hand_to(agent_env, obs, np.array([0.0, 0.90, 0.30]), grip=1.0, steps=50)
    obs_roof = _move_hand_to(agent_env, obs, np.array([0.0, 0.90, 0.00]), grip=1.0, steps=60)
    roof_z = float(obs_roof[2])
    assert roof_z >= table_z + 0.10, (
        f"Cabinet roof probe did not collide solidly (roof_z={roof_z:.3f}m vs table_z={table_z:.3f}m)"
    )

    # Probe C: Adaptive hollow drawer cavity check across 3 interior offsets behind the opened front face
    open_pol = SawyerDrawerOpenV3Policy()
    cav_readings = []
    hollow_found = False
    for dy in (0.10, 0.13, 0.16):
        obs, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)
        for _ in range(120):
            obs, _, _, _, _ = agent_env.step(open_pol.get_action(obs))
        cav_y = float(obs[4:7][1]) + dy
        obs = _move_hand_to(agent_env, obs, np.array([0.0, cav_y, 0.30]), grip=1.0, steps=50)
        obs_cav = _move_hand_to(agent_env, obs, np.array([0.0, cav_y, 0.00]), grip=1.0, steps=70)
        cav_z = float(obs_cav[2])
        cav_readings.append((dy, round(cav_z, 3)))
        if (table_z + 0.02) <= cav_z <= (roof_z - 0.04):
            hollow_found = True
            break

    assert hollow_found, (
        f"Drawer interior failed hollow-box cavity probe (table_z={table_z:.3f}m, "
        f"roof_z={roof_z:.3f}m, probes={cav_readings}; need table_z+0.02 <= cav_z <= roof_z-0.04)"
    )


def test_negative_random_policy_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 7a: Random trajectories fail identically in both Oracle and Agent."""
    for s in (10, 11, 12):
        rng_o = np.random.default_rng(s)
        rng_a = np.random.default_rng(s)

        oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=s % 5)
        a_obs0, _ = agent_env.reset(seed=s, drawer_init_pos=drawer_pos)

        o_res = _run_closed_loop(oracle, o_obs0, lambda _o: rng_o.uniform(-1, 1, size=4), horizon=120)
        a_res = _run_closed_loop(
            agent_env, a_obs0, lambda _o: rng_a.uniform(-1, 1, size=4), horizon=120, check_physics=True
        )
        oracle.close()

        assert o_res["ever_success"] == 0.0
        assert a_res["ever_success"] == 0.0, f"Agent env falsely succeeded on random seed {s}"


def test_negative_missed_grasp_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 7b: Perturbed near-miss policies (hovering high / offset in X) fail in both envs."""
    expert = SawyerDrawerOpenV3Policy()
    offsets = [
        ("hover_above", np.array([0.0, 0.0, 0.12])),
        ("lateral_miss", np.array([0.16, 0.0, 0.0])),
    ]

    for label, offset in offsets:
        def perturbed_policy(obs, off=offset):
            fake = obs.copy()
            fake[4:7] = obs[4:7] + off
            return expert.get_action(fake)

        oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=0)
        a_obs0, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)

        o_res = _run_closed_loop(oracle, o_obs0, perturbed_policy, horizon=160)
        a_res = _run_closed_loop(agent_env, a_obs0, perturbed_policy, horizon=160, check_physics=True)
        oracle.close()

        assert o_res["ever_success"] == 0.0
        assert a_res["ever_success"] == 0.0, f"Agent env falsely succeeded on {label}"
        assert a_res["max_pull"] < 0.03
        assert a_res["max_joint_disp"] < 0.03


def test_negative_wrong_direction_push_equivalence(agent_env: DrawerOpenEnv) -> None:
    """Layer 7c: Pushing +Y into the closed cabinet fails and respects the closed joint stop."""
    def push_into_cabinet_policy(obs):
        hand = obs[:3]
        handle = obs[4:7] + np.array([0.0, 0.0, -0.02])
        if np.linalg.norm(hand[:2] - handle[:2]) > 0.06:
            target = handle + np.array([0.0, 0.0, 0.25])
            delta = np.clip((target - hand) * 4.0, -1.0, 1.0)
        elif abs(hand[2] - handle[2]) > 0.04:
            delta = np.clip((handle - hand) * 4.0, -1.0, 1.0)
        else:
            delta = np.array([0.0, 1.0, 0.0])
        return np.array([delta[0], delta[1], delta[2], -1.0], dtype=np.float32)

    oracle, o_obs0, drawer_pos = _make_oracle_env(task_idx=0)
    a_obs0, _ = agent_env.reset(seed=0, drawer_init_pos=drawer_pos)

    o_res = _run_closed_loop(oracle, o_obs0, push_into_cabinet_policy, horizon=160)
    a_res = _run_closed_loop(agent_env, a_obs0, push_into_cabinet_policy, horizon=160, check_physics=True)
    oracle.close()

    assert o_res["ever_success"] == 0.0
    assert a_res["ever_success"] == 0.0
    assert a_res["handle_y_delta"] <= 0.025
