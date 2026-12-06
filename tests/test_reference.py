import numpy as np

from ball_on_plate.continuous import DT, GATES, cases, first_window, gate_hits, path, reference
from ball_on_plate.io import ASSETS, read_json
from ball_on_plate.policy import cases as training_cases


def test_reference_derivatives_and_complete_cycle():
    for case in cases(True) + [c for c in cases(False) if c["scenario"] == "variable"][:2]:
        times = np.arange(round(case["duration_s"] / DT) + 1) * DT
        point, velocity, acceleration, progress = reference(case, times)
        np.testing.assert_allclose(point[0], point[-1], atol=1e-12)
        np.testing.assert_allclose(velocity[[0, -1]], 0., atol=1e-12)
        np.testing.assert_allclose(acceleration[[0, -1]], 0., atol=1e-12)
        assert progress[0] == 0 and progress[-1] == 1 and np.all(np.diff(progress) > 0)
        np.testing.assert_allclose(np.gradient(point, DT, axis=0)[2:-2], velocity[2:-2], atol=3e-6)


def test_gate_crossings_require_order_direction_and_support():
    for case in cases(True)[:2]:
        phase = np.linspace(0, 1, 2001) * 2 * np.pi * case["direction"] + case["start_phase_rad"]
        xy = path(phase)
        support = np.ones(len(xy), dtype=bool)
        assert len(gate_hits(case, xy, support)) == len(GATES)
        assert len(gate_hits(case, xy[::-1], support)) < len(GATES)
        assert not gate_hits(case, xy, ~support)
        assert not gate_hits(case, xy[::1000], support[::1000])


def test_recovery_window_rejects_interrupted_dwell():
    mask = np.r_[np.ones(99, dtype=bool), False, np.ones(100, dtype=bool)]
    assert first_window(mask, 100) == 100
    assert first_window(mask[:-1], 100) is None


def test_registered_manifest_and_training_splits():
    registered = read_json(ASSETS / "cases.json")
    assert registered == cases(False)
    assert len({case["seed"] for case in registered}) == 120
    training = training_cases()
    assert len(training) == 30
    assert [sum(c["split"] == split for c in training) for split in ("train", "validation", "test")] == [18, 6, 6]
    assert not {c["seed"] for c in training} & {c["seed"] for c in registered}
    for case in [c for c in registered if "pulse" in c]:
        pulse = case["pulse"]
        impulse = np.linalg.norm(pulse["force_xy_n"]) * (pulse["end_tick"] - pulse["start_tick"]) * DT
        assert .0015 <= impulse <= .004
