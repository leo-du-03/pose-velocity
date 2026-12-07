import numpy as np
import pytest

import mathutils as mu
from config import TaskCfg


def _run(env, policy=None):
    while True:
        _, _, term, trunc, info = env.step((policy or env.trace_action)())
        if term or trunc:
            return info["task"]


def test_trace_velocities_match_positions():
    """Analytic velocities agree with the sampled poses: (p[k+1] - p[k]) / dt is the mean of v[k] and v[k+1], and
    likewise for the orientation."""
    from traces import TraceBuilder

    b = TraceBuilder(0.02, [0.3, 0.1, 0.4], mu.yaw_quat(0.3), [1.0, 0, 0])
    q1 = mu.quat_mul(mu.axis_angle_quat([0, 1, 0], 1.0), mu.yaw_quat(-0.5))
    b.move_to([0.5, -0.1, 0.3], q1, 0.8, "approach")
    b.hold(0.1)
    b.ramp([0, 1, 0], 0.0, 0.5, 0.3)
    b.const([0, 1, 0], 0.5, 6, "strike")
    b.ramp([0, 1, 0], 0.5, 0.0, 0.2, "contact")
    tr = b.build()
    fd = np.diff(tr.p, axis=0) / tr.dt
    np.testing.assert_allclose(fd, 0.5 * (tr.v[1:] + tr.v[:-1]), atol=0.02)
    for k in range(len(tr) - 1):
        rv = mu.quat_error(tr.quat[k + 1], tr.quat[k]) / tr.dt
        np.testing.assert_allclose(rv, 0.5 * (tr.w[k] + tr.w[k + 1]), atol=0.05)
    assert np.all(np.abs(np.sum(tr.quat[1:] * tr.quat[:-1], axis=1)) > 0.99)  # no jumps


def test_task_obs_matches_training_env(env, cfg):
    """Checkpoints trained on PoseVelocityEnv must fit the task env's observation."""
    from tasks import TaskEnv

    t = TaskEnv("plate", cfg)
    assert t.observation_space.shape == env.observation_space.shape
    assert t.action_space.shape == env.action_space.shape
    t.close()


# Sweep tests use the reference dirt forces, so they don't depend on how TaskCfg.dirt_forces is tuned.
SWEEP_FORCES = (3.0, 8.0, 14.0)


def test_sweep_trace_cleans_everything(cfg):
    from config import TaskCfg
    from tasks import TaskEnv

    env = TaskEnv("sweep", cfg, TaskCfg(dirt_forces=SWEEP_FORCES))
    env.reset(seed=0)
    for _ in range(2):
        for kp in env.trace.keypoints:  # in the training goal distribution
            assert kp.speed >= 0.99 * cfg.goal.speed_min and kp.direction[2] >= cfg.goal.min_dir_z
        m = _run(env)
        assert m["cleaned"] >= 0.95 and m["keypoints_passed"] == m["keypoints"], m
        env.reset()
    env.close()


def test_sweep_force_gates_cleaning(cfg):
    """Pressing just hard enough for light dirt everywhere removes the light dirt and nothing heavier."""
    from config import TaskCfg
    from tasks import TaskEnv

    env = TaskEnv("sweep", cfg, TaskCfg(dirt_forces=SWEEP_FORCES))
    env.reset(seed=0)
    task = env.task
    light = task.tc.dirt_forces[0] * (1.0 + task.tc.force_margin)
    task._force_profile = lambda s, off: np.full(len(s), light)
    seen = set()
    for _ in range(3):
        env.start_trace(task.build_trace(env))
        m = _run(env)
        assert m["cleaned_l1"] >= 0.9 or np.isnan(m["cleaned_l1"]), m
        for lv in (2, 3):
            if not np.isnan(m[f"cleaned_l{lv}"]):
                seen.add(lv)
                assert m[f"cleaned_l{lv}"] == 0.0, m
        env.reset()
    assert seen
    env.close()


def _pad_over_all_cells(env, rule):
    """Sweep env with every dirt cell moved under the pad's face, all heavy; pad force and sliding speed mocked."""
    task = env.task
    task.tc.sweep_rule = rule
    d = env.data
    R = d.xmat[task.pad_id].reshape(3, 3)
    face = d.xpos[task.pad_id] + R @ np.array([0.0, 0.0, 2 * task.tc.pad_half_thick])
    task.cells_world = np.tile(face, (len(task.cells_xy), 1))
    task.level[:] = len(task.tc.dirt_forces)
    task.required = np.full(len(task.cells_xy), task.tc.dirt_forces[-1])
    task.begin(env)
    return task


@pytest.mark.parametrize("rule, slide, expect_clean", [("scrub", 0.0, False), ("scrub", 0.3, True),
                                                      ("force", 0.0, True)])
def test_sweep_scrub_needs_sliding(cfg, rule, slide, expect_clean):
    """Scrub rule: pressing above the adhesion force in place removes nothing; sliding removes the dirt after
    about scrub_len x adhesion / force of travel. The force rule removes it on contact."""
    from config import TaskCfg
    from tasks import TaskEnv

    env = TaskEnv("sweep", cfg, TaskCfg(dirt_forces=SWEEP_FORCES))
    env.reset(seed=0)
    task = _pad_over_all_cells(env, rule)
    f = 2.0 * task.required[0]
    task.pad_force = lambda e: f
    task._pad_slide_speed = lambda e: slide
    dt = env.model.opt.timestep
    n_needed = task.tc.scrub_len * task.required[0] / (f * slide * dt) if slide > 0 else 1e9
    for _ in range(int(min(n_needed, 2000)) + 2):
        task.measure(env)
    assert task.cleaned.all() == expect_clean and task.cleaned.any() == expect_clean
    env.close()


def test_sweep_scrub_needs_the_adhesion_force(cfg):
    """Sliding below the adhesion force never removes the dirt, however far."""
    from config import TaskCfg
    from tasks import TaskEnv

    env = TaskEnv("sweep", cfg, TaskCfg(dirt_forces=SWEEP_FORCES))
    env.reset(seed=0)
    task = _pad_over_all_cells(env, "scrub")
    task.pad_force = lambda e: 0.9 * task.required[0]
    task._pad_slide_speed = lambda e: 0.3
    for _ in range(5000):  # 3 m of sliding
        task.measure(env)
    assert not task.cleaned.any() and task.scrub.max() == 0.0
    env.close()


# ---------------------------------------------------------------------------------------------------------- slice
def _slice_env(cfg, seed=0):
    from tasks import TaskEnv

    env = TaskEnv("slice", cfg)
    env.reset(seed=seed)
    return env


def _shift_trace(env, fn):
    """Restarts the episode's trace with fn(k, p, quat) -> (p, quat) applied to every sample from the lowering onto
    the loaf on (the approach is left alone)."""
    import copy

    from traces import PHASE

    tr = copy.deepcopy(env.trace)
    k0 = int(np.argmax(tr.phase == PHASE["lower"]))
    for k in range(k0, len(tr)):
        tr.p[k], tr.quat[k] = fn(k, tr.p[k], tr.quat[k])
    env.start_trace(tr)


def test_slice_trace_cuts_through(cfg):
    """Following the trace saws through every kerf column on the line, without crushing or jamming, and the halves
    fall open."""
    env = _slice_env(cfg)
    for _ in range(2):
        tr = env.trace
        assert len(tr.keypoints) >= 8
        assert all(kp.speed >= cfg.goal.speed_min for kp in tr.keypoints)
        m = _run(env)
        assert m["success"], m
        assert m["cut_frac"] > 0.999 and not (m["crushed"] or m["jammed"] or m["off_line"])
        assert m["line_offset"] < 0.5 * env.task_cfg.line_tol
        assert m["bind_deg_max"] < 0.5 * env.task_cfg.bind_deg
        assert m["slice_ratio_mean"] > 2 * env.task_cfg.slice_ratio_min
        assert np.all(env.data.qpos[env.task.hinge_qadr] > 0.2)  # the halves have opened
        env.reset()
    env.close()


def test_slice_push_without_slicing_crushes(cfg):
    """Pressing the edge straight down into the loaf (no motion along the blade) crushes it."""
    from traces import PHASE

    env = _slice_env(cfg)

    def push():
        if env.trace.phase[min(env.task_t, len(env.trace) - 1)] == PHASE["saw"]:
            a = np.zeros(6, np.float32)
            a[2] = -0.1 / cfg.head_v_max
            return a
        return env.trace_action()

    m = _run(env, push)
    assert m["crushed"] and m["fail_reason"] == "crushed" and not m["success"]
    assert env.model.geom_size[env.task.half_gids[0], 2] < 0.5 * env.task.half_size0[0, 2]  # squashed
    env.close()


def test_slice_twisted_blade_jams(cfg):
    """A blade turned 20 deg from the cut plane binds in the loaf: the knife jams and the arm stops."""
    env = _slice_env(cfg)
    twist = mu.axis_angle_quat([0, 0, 1], np.deg2rad(20.0))
    _shift_trace(env, lambda k, p, q: (p, mu.quat_mul(twist, q)))
    m = _run(env)
    assert m["jammed"] and m["fail_reason"] == "jammed" and not m["success"]
    head0 = env._head_state()[0]
    for _ in range(5):  # the knife stays stuck whatever the policy asks
        env.step(np.array([0, 0, 1.0, 0, 0, 0], np.float32))
    assert np.linalg.norm(env._head_state()[0] - head0) < 0.01
    env.close()


def test_slice_off_the_line(cfg):
    """A clean cut 3 cm beside the marked line goes through but fails: the halves stay shut."""
    env = _slice_env(cfg)
    n = env.task.n
    _shift_trace(env, lambda k, p, q: (p + 0.03 * n, q))
    m = _run(env)
    assert m["off_line"] and m["fail_reason"] == "off_line" and not m["success"]
    assert m["line_offset"] > env.task_cfg.line_tol and m["cut_frac"] > 0.99
    assert np.all(env.data.qpos[env.task.hinge_qadr] < 0.05)
    env.close()


def test_slice_obs_matches_training_env(cfg):
    from env import PoseVelocityEnv
    from tasks import TaskEnv

    t = TaskEnv("slice", cfg)
    e = PoseVelocityEnv(cfg)
    assert t.observation_space.shape == e.observation_space.shape
    assert t.action_space.shape == e.action_space.shape
    t.close()
    e.close()


def test_flick_egg_settles_in_cradle(cfg):
    """The episode starts with the spatula (nearly) flat and the egg at rest in its cradle; holding still keeps it
    there and never releases it."""
    from tasks import SPATULA_UP, TaskEnv

    env = TaskEnv("flick", cfg)
    env.reset(seed=0)
    task = env.task
    up = mu.rotate(env._tool_quat(), SPATULA_UP)
    assert np.degrees(np.arccos(up[2])) < env.task_cfg.flick_start_pitch_deg + 2.0
    p, v = task._egg(env)
    assert np.linalg.norm(task._egg_rel(env, p)) < 0.003 and np.linalg.norm(v) < 0.01
    for _ in range(50):
        env.step(np.zeros(env.action_space.shape))
    p, v = task._egg(env)
    assert np.linalg.norm(task._egg_rel(env, p)) < 0.005 and not task.st["released"] and task.st["fail"] is None
    env.close()


def test_flick_trace_lands_in_bowl(cfg):
    """The reference follower flicks the egg into the bowl. The keypoints are dense and training-like (speed, height),
    and the trace starts flat, pitches tip-up during the launch, and stays within the angular speed limit."""
    from tasks import SPATULA_UP, TaskEnv

    env = TaskEnv("flick", cfg)
    env.set_curriculum(1.0)
    env.reset(seed=1)
    tc, gc = env.task_cfg, cfg.goal
    for _ in range(3):
        tr = env.trace
        kp = np.array([g.p for g in tr.keypoints])
        assert len(kp) >= 8
        # Every flick_kp_every steps, except across the turn at the release (no goals while the velocity turns).
        steps = np.diff(tr.keypoint_idx)
        gaps = np.linalg.norm(np.diff(kp, axis=0), axis=1)
        dense = steps <= tc.flick_kp_every
        assert (~dense).sum() <= 1 and steps.max() <= tc.flick_drop_steps + 4
        assert gaps[dense].max() < 0.025
        for g in tr.keypoints:
            assert gc.speed_min - 1e-6 <= g.speed <= cfg.curriculum.speed_max[1] + 1e-6
            assert gc.height[0] <= g.p[2] - env.rinfo.table_top <= gc.height[1]
        tilt = lambda q: np.degrees(np.arccos(mu.rotate(q, SPATULA_UP)[2]))  # noqa: E731
        assert tilt(tr.quat[0]) < tc.flick_start_pitch_deg + 2.0
        k_rel = tr.meta["release_index"]
        assert tilt(tr.quat[k_rel]) - tilt(tr.quat[0]) == pytest.approx(tr.meta["pitch_deg"], abs=0.5)
        assert np.linalg.norm(tr.w, axis=1).max() <= cfg.head_w_max
        m = _run(env)
        assert m["success"] and m["released"] and m["land_err"] < 0.02, m
        assert m["keypoints_passed"] == m["keypoints"], m
        assert m["bowl_dist"] > 0.05  # a throw, not a drop
        env.reset()
    env.close()


def test_flick_zero_policy_doesnt_release(cfg):
    from tasks import TaskEnv

    env = TaskEnv("flick", cfg)
    env.reset(seed=2)
    m = _run(env, lambda: np.zeros(env.action_space.shape))
    assert not m["success"] and m["fail_reason"] == "not_released", m
    env.close()


def test_flick_obs_matches_training_env(cfg):
    from env import PoseVelocityEnv
    from tasks import TaskEnv

    t = TaskEnv("flick", cfg)
    e = PoseVelocityEnv(cfg)
    assert t.observation_space.shape == e.observation_space.shape
    assert t.action_space.shape == e.action_space.shape
    t.close()
    e.close()


def test_joint_vel_task_env_calibrates_like_head_twist(cfg):
    """A joint_vel TaskEnv calibrates in head_twist (TaskEnv.rollout), so the same seed gives the same instance and
    force target as in head_twist; afterwards the env is back in joint_vel with its own observation."""
    import dataclasses

    from tasks import TaskEnv

    envs = {m: TaskEnv("plate", dataclasses.replace(cfg, action_mode=m), TaskCfg()) for m in ("head_twist", "joint_vel")}
    for e in envs.values():
        e.set_curriculum(1.0)
        e.reset(seed=3)
    h, j = envs["head_twist"], envs["joint_vel"]
    assert j.cfg.action_mode == "joint_vel"
    assert j.trace.meta["force_target"] == pytest.approx(h.trace.meta["force_target"], rel=1e-9)
    np.testing.assert_allclose(j.trace.p, h.trace.p, atol=1e-12)
    obs, *_ = j.step(j.trace_action())
    assert obs.shape == j.observation_space.shape
    assert j.observation_space.shape[0] == h.observation_space.shape[0] + 30  # kin_obs
    for e in envs.values():
        e.close()
