from __future__ import annotations

import pytest

from planner import RevisitTransitionCosts
from planner.sparta import FRAMEWORK_NAME, FRAMEWORK_TITLE


def test_sparta_is_a_name_not_an_api_vocabulary() -> None:
    assert FRAMEWORK_NAME == "SPARTA"
    assert FRAMEWORK_TITLE == (
        "Spatiotemporal Pareto Acquisition-Regime Trajectory Allocation"
    )


def test_revisit_transition_costs() -> None:

    costs = RevisitTransitionCosts(((0, 3), (100, 5)), 125, 100, 0.9)
    assert costs.turn_s(50, 125) == 4
    assert costs.turn_s(200, 225) == 7
    assert costs.gap_saving_s(200, 100, 200) < 0
    assert costs.gap_saving_s(400, 100, 200) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        costs.turn_s(float("nan"), 0)
    with pytest.raises(ValueError):
        costs.gap_saving_s(200, 100, 90)
    with pytest.raises(ValueError):
        RevisitTransitionCosts(((0, 2), (0, 4)), 125, 100, 0.9)
