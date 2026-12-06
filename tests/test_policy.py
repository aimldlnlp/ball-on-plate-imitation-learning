import numpy as np
import pytest
import torch

from ball_on_plate import continuous, evaluate, train_bc
from ball_on_plate.audit import audit
from ball_on_plate.io import ASSETS, read_json
from ball_on_plate.policy import Feedforward, Network, cases, features


def test_teacher_and_feature_timing():
    case = cases()[0]
    obs = torch.zeros(18)
    obs[4:6] = torch.from_numpy(np.asarray(case["goal_xy_m"], dtype=np.float32))
    obs[:2] = obs[4:6]
    teacher = Feedforward(case, 16., 8.)
    assert torch.allclose(teacher(obs), torch.zeros(2))
    assert torch.isfinite(teacher(obs)).all()
    observations = np.zeros((3, 18), dtype=np.float32)
    actual = features(case, {"policy_observations": observations})
    _, velocity, acceleration, _ = continuous.reference(case, np.arange(3) * .02)
    np.testing.assert_allclose(actual[:, 18:20], velocity)
    np.testing.assert_allclose(actual[:, 20:22], acceleration, atol=1e-8)
    assert Network(np.zeros(22), np.ones(22))(torch.from_numpy(actual)).shape == (3, 2)


def test_learned_evaluation_never_calls_teacher(tmp_path, monkeypatch):
    def forbidden_teacher(*args):
        raise AssertionError("Teacher was called during learned evaluation")
    monkeypatch.setattr(evaluate, "Feedforward", forbidden_teacher)
    rows = evaluate.run(tmp_path / "run", case_ids=["highest-62301"], controller="learned")
    assert len(rows) == 1 and rows[0]["expert_calls"] == 0
    assert rows[0]["classification"] == "failure" and rows[0]["termination"] == "collision"
    assert rows[0]["events"][-1]["time_s"] == pytest.approx(2.616)
    with pytest.raises(FileExistsError):
        evaluate.run(tmp_path / "run", case_ids=["highest-62301"], controller="learned")


def test_unknown_case_is_rejected_before_output(tmp_path):
    with pytest.raises(ValueError, match="Unknown registered"):
        evaluate.run(tmp_path / "bad", case_ids=["missing-case"])
    assert not (tmp_path / "bad").exists()


def test_training_stops_when_demonstrations_fail(tmp_path, monkeypatch):
    def failed_rollout(*args):
        return dict(classification="failure", termination="collision", metrics={"rmse_m": .1}), {"time": np.array([.002])}
    def forbidden_optimizer(*args, **kwargs):
        raise AssertionError("Training started before expert gate passed")
    monkeypatch.setattr(train_bc.continuous, "rollout", failed_rollout)
    monkeypatch.setattr(torch.optim, "Adam", forbidden_optimizer)
    train_bc.run(tmp_path / "failed-expert")
    assert not (tmp_path / "failed-expert/checkpoint.pt").exists()
    assert not (tmp_path / "failed-expert/dataset.npz").exists()


def test_archived_outcomes_and_raw_examples():
    from pathlib import Path
    result = audit(Path(__file__).resolve().parents[1] / "results")
    assert result["registered_rollouts"] == 240 and result["raw_traces_checked"] == 3
