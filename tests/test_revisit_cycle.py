from __future__ import annotations

import pytest

from planner import prediction_radius_um, score_revisit_cycle


def test_cyclic_gap_includes_return_and_counts_complete_windows() -> None:
    opts = dict(cycle_s=10.0, observation_s=1.0, revisit_s=8.0, horizon_s=23.0)
    score = score_revisit_cycle(
        [(2, 1), (4, 2)],
        targets=3,
        cycle_s=opts["cycle_s"],
        observation_s=opts["observation_s"],
        revisit_s=opts["revisit_s"],
        horizon_s=opts["horizon_s"],
    )
    assert score.visits == 5 and score.max_gap_s == 8
    assert score.target_seconds == 63 and score.observed_target_seconds == 15
    assert not score_revisit_cycle(
        [(2, 1), (3, 1)],
        cycle_s=opts["cycle_s"],
        observation_s=opts["observation_s"],
        revisit_s=opts["revisit_s"],
        horizon_s=opts["horizon_s"],
    ).qualified
    assert not score_revisit_cycle(
        [(2, 1), (4, 0.9)],
        cycle_s=opts["cycle_s"],
        observation_s=opts["observation_s"],
        revisit_s=opts["revisit_s"],
        horizon_s=opts["horizon_s"],
    ).qualified


def test_one_visit_is_not_a_series() -> None:
    opts = dict(cycle_s=10.0, observation_s=1.0, revisit_s=10.0, horizon_s=10.0)
    assert not score_revisit_cycle(
        [(0, 1)],
        cycle_s=opts["cycle_s"],
        observation_s=opts["observation_s"],
        revisit_s=opts["revisit_s"],
        horizon_s=opts["horizon_s"],
    ).qualified
    with pytest.raises(ValueError):
        score_revisit_cycle(
            [(1, 2), (2, 1)],
            cycle_s=opts["cycle_s"],
            observation_s=opts["observation_s"],
            revisit_s=opts["revisit_s"],
            horizon_s=opts["horizon_s"],
        )
    with pytest.raises(ValueError):
        score_revisit_cycle(
            [(1, float("nan"))],
            cycle_s=opts["cycle_s"],
            observation_s=opts["observation_s"],
            revisit_s=opts["revisit_s"],
            horizon_s=opts["horizon_s"],
        )


def test_prediction_needs_overlap_and_widens_with_gap() -> None:
    def radius(n: int, gap: float) -> float:
        return prediction_radius_um(
            frames=n,
            frame_period_s=0.02,
            gap_s=gap,
            localization_um=0.1,
            registration_um=0.1,
            diffusion_um2_s=0.01,
            velocity_error_um_s=0.05,
        )

    assert radius(30, 1) < radius(3, 1) < radius(3, 10)
    with pytest.raises(ValueError):
        radius(1, 0)
