import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ball_on_plate.io import ASSETS, load_config, verify_assets
from ball_on_plate.runtime import FOUNDATION, RateLimiter, ScrewPlant, orientation, reset_case, tray_coordinates
from ball_on_plate.policy import cases


def test_packaged_assets_and_visual_physics():
    assert len(verify_assets()["files"]) >= 70
    physical = mj.MjModel.from_xml_path(str(ASSETS / "ball.xml"))
    visual = mj.MjModel.from_xml_path(str(ASSETS / "display.xml"))
    assert physical.opt.timestep == .002
    assert (physical.nq, physical.nv, physical.nu) == (visual.nq, visual.nv, visual.nu)
    for key in ("qpos0", "jnt_axis", "jnt_range", "actuator_gainprm", "actuator_ctrlrange", "eq_data"):
        np.testing.assert_array_equal(getattr(physical, key), getattr(visual, key))
    for i in range(physical.nbody):
        name = physical.body(i).name
        if name:
            for key in ("mass", "inertia", "ipos", "iquat"):
                np.testing.assert_array_equal(getattr(physical.body(name), key), getattr(visual.body(name), key))
    mesh = visual.geom_type == mj.mjtGeom.mjGEOM_MESH
    assert mesh.sum() == 64
    assert not visual.geom_contype[mesh].any() and not visual.geom_conaffinity[mesh].any()


def test_reset_reproduces_initial_state_after_physical_steps():
    plant = ScrewPlant(mj.MjModel.from_xml_path(str(ASSETS / "ball.xml")), load_config(FOUNDATION))
    case = cases()[0]
    reset_case(plant, case)
    before = np.r_[plant.data.qpos, plant.data.qvel, plant.data.ctrl].copy()
    plant.servo(plant.rotation @ orientation([.02, -.01]))
    for _ in range(50):
        mj.mj_step(plant.model, plant.data)
    assert not np.array_equal(plant.data.qpos, before[:plant.model.nq])
    reset_case(plant, case)
    np.testing.assert_array_equal(np.r_[plant.data.qpos, plant.data.qvel, plant.data.ctrl], before)


def test_limiter_rejects_invalid_actions_and_bounds_motion():
    cfg = load_config(FOUNDATION)
    limiter = RateLimiter(cfg)
    for invalid in ([np.nan, 0.], [0.], [0., np.inf]):
        with pytest.raises(ValueError):
            limiter.advance(invalid)
    previous = np.zeros(2)
    for _ in range(100):
        angle, rate = limiter.advance([100., -100.])
        assert np.all(abs(angle) <= limiter.limit)
        assert np.all(abs(rate) <= limiter.rate_limit + 1e-12)
        # The original limiter prioritizes the position boundary over the acceleration ramp.
        if np.all(abs(angle) < limiter.limit - 1e-12):
            assert np.all(abs(rate - previous) <= limiter.acceleration * limiter.dt + 1e-12)
        previous = rate


def test_moving_frame_velocity_matches_finite_difference():
    rotation = Rotation.from_euler("z", .6).as_matrix()
    omega = np.array([.3, -.18, .42])
    origin = np.array([.4, -.2, .6]); velocity = np.array([.2, .1, -.06])
    ball = np.array([.45, -.23, .62]); ball_velocity = np.array([-.03, .09, .06])
    position, speed = tray_coordinates(rotation, origin, velocity, omega, ball, ball_velocity)
    epsilon = 1e-6
    next_position = (Rotation.from_rotvec(omega * epsilon).as_matrix() @ rotation).T @ (
        ball + (ball_velocity - velocity) * epsilon - origin)
    np.testing.assert_allclose(speed, (next_position - position) / epsilon, atol=1e-7)
