import torch

from evals.simu_env_planning.planning.planning.objectives import TrajectoryDistMPCObjective
from evals.video_generation.goal_schedule import frame_at_step


def test_trajectory_cost_is_zero_when_the_rollout_matches():
    target = torch.zeros(3, 1, 4)
    predicted = torch.zeros(4, 2, 4)  # one context step plus three predicted steps
    loss = TrajectoryDistMPCObjective(None, target)(predicted, actions=None)
    assert loss.shape == (2,)
    assert torch.allclose(loss, torch.zeros(2))


def test_lockstep_frame_follows_elapsed_time():
    assert frame_at_step(0, 16, 20, 49) == 0
    assert frame_at_step(5, 16, 20, 49) == 4
    assert frame_at_step(60, 16, 20, 49) == 48
