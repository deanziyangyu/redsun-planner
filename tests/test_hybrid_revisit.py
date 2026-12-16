from __future__ import annotations

import json
from typing import Any, Callable

import pytest

from planner import (
    BroomSpeedBrackets,
    HybridCandidate,
    HybridComparison,
    HybridField,
    HybridGeometry,
    HybridLandingBudget,
    HybridLeg,
    HybridObservation,
    HybridObservationRecord,
    HybridSettings,
    HybridTarget,
    HybridTransitionCosts,
    LandingTransferCosts,
    RevisitTransitionCosts,
    build_hybrid_candidate,
    build_landing_candidate,
    build_treadmill_candidate,
    compare_candidates,
    score_hybrid_row,
    score_revisit_cycle,
)


def model() -> tuple[HybridGeometry, HybridObservation, HybridTransitionCosts]:
    geometry = HybridGeometry(swath_x_um=60.0, swath_y_um=30.0)
    observation = HybridObservation(frames=10, frame_period_s=0.05)
    landing = LandingTransferCosts(
        base_s=0.3,
        x_start_s=0.2,
        y_start_s=0.2,
        x_um_s=0.002,
        y_um_s=0.002,
    )
    treadmill = RevisitTransitionCosts(
        turn_knots=((0.0, 1.0), (200.0, 2.0)),
        included_cross_um=50.0,
        extrapolation_um_s=100.0,
        speed_change_s=0.1,
    )
    transitions = HybridTransitionCosts(
        landing=landing, treadmill=treadmill, minimum_lane_gap_s=1.0
    )
    return geometry, observation, transitions


def settings_for(
    limit_s: float = 30.0,
    travel_axis: str = "Y",
    scope: str = "All",
    x_bounds_um: tuple[float, float] | None = None,
    y_bounds_um: tuple[float, float] | None = None,
) -> HybridSettings:
    geometry, observation, transitions = model()
    return HybridSettings(
        geometry=geometry,
        observation=observation,
        limit_s=limit_s,
        speeds=BroomSpeedBrackets(slow_um_s=100.0, fast_um_s=200.0),
        transitions=transitions,
        travel_axis=travel_axis,
        scope=scope,
        x_bounds_um=x_bounds_um,
        y_bounds_um=y_bounds_um,
    )


def sparse_and_dense() -> tuple[list[HybridField], list[HybridTarget]]:
    """Twelve sparse lane targets plus six dense high-priority field targets."""
    fields: list[HybridField] = []
    targets: list[HybridTarget] = []
    next_target = 0
    for index in range(12):
        y = -330.0 + 60.0 * index
        fields.append(HybridField(field_id=index, x_um=0.0, y_um=y, priority=1.0))
        targets.append(HybridTarget(next_target, 0.0, y, index))
        next_target += 1
    dense = len(fields)
    fields.append(HybridField(field_id=dense, x_um=200.0, y_um=-330.0, priority=5.0))
    for offset in range(6):
        targets.append(
            HybridTarget(
                target_id=next_target,
                x_um=195.0 + (offset % 2) * 10.0,
                y_um=-335.0 + (offset // 2) * 5.0,
                field=dense,
                priority=2.0,
            )
        )
        next_target += 1
    return fields, targets


def landing_favoured() -> tuple[list[HybridField], list[HybridTarget]]:
    """Two adjacent dense fields where visiting both by landing is cheapest."""
    fields = [
        HybridField(field_id=0, x_um=0.0, y_um=0.0, priority=2.0),
        HybridField(field_id=1, x_um=60.0, y_um=0.0, priority=1.0),
    ]
    targets: list[HybridTarget] = []
    next_target = 0
    for field_id, x in ((0, 0.0), (1, 60.0)):
        for offset in range(6):
            targets.append(
                HybridTarget(
                    target_id=next_target,
                    x_um=x - 5.0 + (offset % 2) * 10.0,
                    y_um=-5.0 + (offset // 2) * 5.0,
                    field=field_id,
                )
            )
            next_target += 1
    return fields, targets


def x_axis_case() -> tuple[list[HybridField], list[HybridTarget]]:
    """Build a lane along X with one dense higher-priority field off it."""
    fields: list[HybridField] = []
    targets: list[HybridTarget] = []
    next_target = 0
    for index in range(8):
        x = -210.0 + 60.0 * index
        fields.append(HybridField(field_id=index, x_um=x, y_um=0.0, priority=1.0))
        targets.append(HybridTarget(next_target, x, 0.0, index))
        next_target += 1
    dense = len(fields)
    fields.append(HybridField(field_id=dense, x_um=-210.0, y_um=100.0, priority=5.0))
    for offset in range(6):
        targets.append(
            HybridTarget(
                target_id=next_target,
                x_um=-215.0 + (offset % 2) * 10.0,
                y_um=95.0 + (offset // 2) * 5.0,
                field=dense,
                priority=2.0,
            )
        )
        next_target += 1
    # A target far off its field's cross-axis station is not observable by the
    # field landing or by the lane at the field's cross-axis station.
    targets.append(HybridTarget(next_target, -210.0, 200.0, 0))
    return fields, targets


def test_broom_speed_brackets_and_effective_speed() -> None:
    brackets = BroomSpeedBrackets(slow_um_s=100.0, fast_um_s=200.0)
    assert (
        brackets.effective_slow_um_s(
            swath_along_um=30.0, observation_s=0.5, frame_period_s=0.05
        )
        == 100.0
    )
    assert brackets.effective_slow_um_s(
        swath_along_um=30.0, observation_s=5.0, frame_period_s=0.05
    ) == pytest.approx(60.0 / 5.05)
    assert brackets.effective_slow_um_s(
        swath_along_um=30.0, observation_s=0.5, frame_period_s=0.05, margin_um=10.0
    ) == pytest.approx(50.0 / 0.55)
    assert brackets.transfer_s(200.0) == 1.0
    with pytest.raises(ValueError, match="fast_um_s"):
        BroomSpeedBrackets(slow_um_s=100.0, fast_um_s=90.0)
    with pytest.raises(ValueError):
        brackets.effective_slow_um_s(
            swath_along_um=5.0,
            observation_s=1.0,
            frame_period_s=0.05,
            margin_um=10.0,
        )
    with pytest.raises(ValueError):
        brackets.transfer_s(-1.0)


def test_landing_and_treadmill_transition_costs() -> None:
    landing = LandingTransferCosts(0.3, 0.2, 0.2, 0.002, 0.002)
    assert landing.move_s((0.0, 0.0), (0.0, 0.0)) == 0.3
    assert landing.move_s((0.0, 0.0), (100.0, 0.0)) == 0.7
    assert landing.move_s((0.0, 0.0), (100.0, 50.0)) == 0.3 + 0.2 + 0.2 + 0.2 + 0.1
    treadmill = RevisitTransitionCosts(
        turn_knots=((0.0, 1.0), (200.0, 2.0)),
        included_cross_um=50.0,
        extrapolation_um_s=100.0,
        speed_change_s=0.1,
    )
    transitions = HybridTransitionCosts(
        landing=landing, treadmill=treadmill, minimum_lane_gap_s=1.0
    )
    # Landing to landing uses only the landing XY fit.
    assert (
        transitions.transfer_s(
            (0.0, 0.0),
            (100.0, 0.0),
            from_kind="landing",
            to_kind="landing",
            travel_axis="Y",
        )
        == 0.7
    )
    # Treadmill to treadmill uses the larger of the lane gap and lane fit.
    assert transitions.transfer_s(
        (0.0, 0.0),
        (100.0, 0.0),
        from_kind="treadmill",
        to_kind="treadmill",
        travel_axis="Y",
    ) == pytest.approx(1.5)
    # Mixed transfers use the landing fit floored by the minimum lane gap.
    assert (
        transitions.transfer_s(
            (0.0, 0.0),
            (100.0, 0.0),
            from_kind="landing",
            to_kind="treadmill",
            travel_axis="Y",
        )
        == 1.0
    )
    assert transitions.transfer_s(
        (0.0, 0.0),
        (100.0, 500.0),
        from_kind="treadmill",
        to_kind="landing",
        travel_axis="Y",
    ) == pytest.approx(0.3 + 0.2 + 0.2 + 0.2 + 1.0)
    with pytest.raises(ValueError):
        HybridTransitionCosts(
            landing=landing, treadmill=treadmill, minimum_lane_gap_s=-1.0
        )
    with pytest.raises(ValueError):
        transitions.transfer_s(
            (0.0, 0.0), (1.0, 1.0), from_kind="bad", to_kind="landing", travel_axis="Y"
        )


def test_hybrid_candidate_mixes_landing_and_treadmill_windows() -> None:
    fields, targets = sparse_and_dense()
    settings = settings_for()
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    assert isinstance(candidate, HybridCandidate)
    assert candidate.method == 8 and candidate.axis == "XY"
    assert candidate.scope == "All"
    assert candidate.frames == 10 and candidate.frame_period_s == 0.05
    assert candidate.observation_s == pytest.approx(0.5)
    assert candidate.limit_s == 30.0
    assert candidate.period_s == pytest.approx(candidate.time_s)
    assert candidate.time_s <= candidate.limit_s
    assert candidate.qualified == 18
    assert candidate.fields == 13
    stationary = [leg for leg in candidate.legs if leg.stationary]
    moving = [leg for leg in candidate.legs if leg.moving]
    assert len(stationary) == 1 and len(moving) == 1
    assert stationary[0].x_um == stationary[0].to_x_um == 200.0
    assert stationary[0].y_um == stationary[0].to_y_um == -330.0
    assert stationary[0].speed_um_s == 0.0
    assert moving[0].axis == "Y"
    assert moving[0].x_um == moving[0].to_x_um == 0.0
    assert moving[0].y_um != moving[0].to_y_um
    assert moving[0].speed_um_s == 100.0
    # Mixed legs are ordered, disjoint and inside the one active loop.
    previous_end = 0.0
    for leg in candidate.legs:
        assert leg.start_s >= previous_end - 1e-9
        previous_end = leg.end_s
    assert candidate.legs[-1].end_s < candidate.time_s
    landing_records = [o for o in candidate.observations if o.mode == "landing"]
    treadmill_records = [o for o in candidate.observations if o.mode == "treadmill"]
    assert len(landing_records) == 6 and len(treadmill_records) == 12
    assert {r.target_id for r in landing_records} == set(range(12, 18))
    assert {r.target_id for r in treadmill_records} == set(range(12))
    assert len(candidate.target_ids) == len(set(candidate.target_ids)) == 18
    # Landing windows start with the burst; treadmill windows are frame aligned
    # and contained in the moving leg.
    for observation in landing_records:
        leg = candidate.legs[observation.leg_index]
        assert observation.start_s == pytest.approx(leg.start_s)
        assert observation.end_s == pytest.approx(leg.end_s)
        assert observation.duration_s == pytest.approx(0.5)
    for observation in treadmill_records:
        leg = candidate.legs[observation.leg_index]
        offset = observation.start_s - leg.start_s
        assert offset >= -1e-9
        frames = offset / 0.05
        assert abs(frames - round(frames)) < 1e-6
        assert observation.end_s <= leg.end_s + 1e-9
        assert observation.duration_s == pytest.approx(0.5)
    # The joint score is exactly the sum of the per-target revisit integrals.
    expected = 0.0
    for observation in candidate.observations:
        score = score_revisit_cycle(
            [(observation.start_s, observation.duration_s)],
            cycle_s=candidate.period_s,
            observation_s=candidate.observation_s,
            revisit_s=candidate.limit_s,
            horizon_s=3600.0,
        )
        assert score.qualified
        expected += observation.priority * score.target_seconds
    assert candidate.target_seconds == pytest.approx(expected)
    assert candidate.hours == pytest.approx(expected / 3600.0)
    assert candidate.min_visits == min(score.visits for score in candidate.scores)
    assert candidate.max_visits == max(score.visits for score in candidate.scores)
    assert candidate.provenance.landing_field_ids == (12,)
    assert candidate.provenance.treadmill_lane_stations_um == (0.0,)
    assert candidate.provenance.uncovered_target_ids == ()
    assert candidate.provenance.effective_slow_um_s == 100.0
    assert len(candidate.provenance.universe_sha256) == 64


def test_candidate_row_round_trip_and_scoring() -> None:
    fields, targets = sparse_and_dense()
    settings = settings_for()
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    row = candidate.to_row()
    assert set(row) == {
        "scope",
        "frames",
        "m",
        "axis",
        "limit",
        "period",
        "time",
        "base",
        "qualified",
        "fields",
        "hours",
        "minVisits",
        "maxVisits",
        "ids",
        "legs",
    }
    assert row["m"] == 8 and row["axis"] == "XY" and row["base"] == 0
    assert row["ids"] == list(candidate.target_ids)
    assert row["legs"] == [leg.to_row() for leg in candidate.legs]
    parsed = json.loads(json.dumps(row))
    score = score_hybrid_row(
        parsed,
        targets=targets,
        fields=fields,
        geometry=settings.geometry,
        observation=settings.observation,
    )
    assert score.hours == pytest.approx(candidate.hours)
    assert score.qualified == candidate.qualified
    assert score.fields == candidate.fields
    assert score.min_visits == candidate.min_visits
    assert score.max_visits == candidate.max_visits
    assert score.target_seconds == pytest.approx(candidate.target_seconds)
    record = candidate.to_record()
    assert record["row"] == row
    provenance = record["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["landing_field_ids"] == [12]
    assert len(provenance["observations"]) == len(candidate.observations)


def test_comparison_selects_hybrid_when_better() -> None:
    fields, targets = sparse_and_dense()
    settings = settings_for()
    hybrid = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    landing = build_landing_candidate(targets, fields, settings=settings)
    treadmill = build_treadmill_candidate(targets, fields, settings=settings)
    assert landing.method == 7 and landing.axis == "XY"
    assert treadmill.method == 5 and treadmill.axis == "Y"
    assert landing.qualified == treadmill.qualified == hybrid.qualified == 18
    assert hybrid.time_s < landing.time_s < treadmill.time_s
    comparison = compare_candidates((treadmill, hybrid, landing))
    assert isinstance(comparison, HybridComparison)
    assert comparison.hybrid_selected
    assert comparison.winner is hybrid
    assert [item.method for item in comparison.ranking] == [8, 7, 5]
    assert comparison.ranking[0].hours > comparison.ranking[1].hours
    assert comparison.ranking[1].hours > comparison.ranking[2].hours
    # Candidates from different limits, scopes or target universes are rejected.
    other_limit = build_hybrid_candidate(
        targets,
        fields,
        settings=settings_for(limit_s=40.0),
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    with pytest.raises(ValueError, match="limit_s"):
        compare_candidates((hybrid, other_limit))
    subset_targets = [target for target in targets if target.field != 0]
    subset_hybrid = build_hybrid_candidate(
        subset_targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    with pytest.raises(ValueError, match="targets"):
        compare_candidates((hybrid, subset_hybrid))
    other_scope = build_hybrid_candidate(
        targets,
        fields,
        settings=settings_for(scope="Top5"),
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    with pytest.raises(ValueError, match="scope"):
        compare_candidates((hybrid, other_scope))


def test_comparison_does_not_select_hybrid_when_landing_is_better() -> None:
    fields, targets = landing_favoured()
    settings = settings_for()
    hybrid = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    landing = build_landing_candidate(targets, fields, settings=settings)
    treadmill = build_treadmill_candidate(targets, fields, settings=settings)
    assert hybrid.qualified == landing.qualified == treadmill.qualified == 12
    assert landing.time_s < hybrid.time_s
    comparison = compare_candidates((hybrid, landing, treadmill))
    assert not comparison.hybrid_selected
    assert comparison.winner is landing
    assert [item.method for item in comparison.ranking] == [7, 8, 5]
    # The hybrid still contains both modes: one landing and the second field's lane.
    assert any(leg.stationary for leg in hybrid.legs)
    assert any(leg.moving for leg in hybrid.legs)
    assert hybrid.provenance.landing_field_ids == (0,)
    assert hybrid.provenance.treadmill_lane_stations_um == (60.0,)


def test_landing_budget_time_and_mixed_requirement() -> None:
    fields, targets = sparse_and_dense()
    settings = settings_for()
    # A landing time budget selects only the dense field.
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_time_s=1.5),
    )
    assert candidate.provenance.landing_field_ids == (12,)
    # Landing every field leaves no remaining target for a treadmill lane.
    with pytest.raises(ValueError, match="treadmill lane"):
        build_hybrid_candidate(
            targets,
            fields,
            settings=settings,
            landing_budget=HybridLandingBudget(max_fields=13),
        )
    # Explicit validation and the limit are enforced.
    with pytest.raises(ValueError, match="exactly one"):
        build_hybrid_candidate(
            targets,
            fields,
            settings=settings,
            landing_budget=HybridLandingBudget(max_fields=1),
            landing_field_ids=(12,),
        )
    with pytest.raises(ValueError, match="exactly one"):
        build_hybrid_candidate(targets, fields, settings=settings)
    with pytest.raises(ValueError, match="no treadmill lane"):
        build_hybrid_candidate(
            targets,
            fields,
            settings=settings_for(limit_s=9.0),
            landing_budget=HybridLandingBudget(max_fields=1),
        )
    with pytest.raises(ValueError, match="observes no target"):
        build_hybrid_candidate(
            targets,
            fields,
            settings=settings,
            landing_field_ids=(99,),
        )
    with pytest.raises(ValueError):
        HybridLandingBudget()
    with pytest.raises(ValueError):
        HybridLandingBudget(max_fields=0)
    with pytest.raises(ValueError):
        HybridLandingBudget(max_time_s=-1.0)


def test_x_axis_lanes_and_uncovered_targets() -> None:
    fields, targets = x_axis_case()
    settings = settings_for(travel_axis="X")
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    assert candidate.method == 8 and candidate.axis == "XY"
    moving = [leg for leg in candidate.legs if leg.moving]
    assert moving and all(leg.axis == "X" for leg in moving)
    assert all(leg.y_um == leg.to_y_um == 0.0 for leg in moving)
    assert candidate.provenance.travel_axis == "X"
    assert candidate.provenance.landing_field_ids == (8,)
    assert candidate.provenance.treadmill_lane_stations_um == (0.0,)
    assert candidate.qualified == 14
    assert 14 in candidate.provenance.uncovered_target_ids
    assert 14 not in candidate.target_ids
    # The row scorer applies the same field-cross-axis lane assignment.
    score = score_hybrid_row(
        candidate.to_row(),
        targets=targets,
        fields=fields,
        geometry=settings.geometry,
        observation=settings.observation,
    )
    assert score.hours == pytest.approx(candidate.hours)
    assert score.qualified == 14


def test_long_window_reduces_slow_speed_and_keeps_alignment() -> None:
    fields, targets = sparse_and_dense()
    geometry, _, transitions = model()
    observation = HybridObservation(frames=40, frame_period_s=0.05)
    settings = HybridSettings(
        geometry=geometry,
        observation=observation,
        limit_s=120.0,
        speeds=BroomSpeedBrackets(slow_um_s=100.0, fast_um_s=200.0),
        transitions=transitions,
    )
    expected_slow = 60.0 / (2.0 + 0.05)
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    moving = [leg for leg in candidate.legs if leg.moving]
    assert moving
    assert all(leg.speed_um_s == pytest.approx(expected_slow) for leg in moving)
    for observation_record in candidate.observations:
        if observation_record.mode != "treadmill":
            continue
        leg = candidate.legs[observation_record.leg_index]
        offset = observation_record.start_s - leg.start_s
        frames = offset / 0.05
        assert abs(frames - round(frames)) < 1e-6
        assert observation_record.start_s + 2.0 <= leg.end_s + 1e-9
    assert candidate.qualified == 18
    score = score_hybrid_row(
        candidate.to_row(),
        targets=targets,
        fields=fields,
        geometry=geometry,
        observation=observation,
    )
    assert score.hours == pytest.approx(candidate.hours)


def test_stage_bounds_clip_lanes_and_report_uncovered_targets() -> None:
    fields, targets = sparse_and_dense()
    extra = HybridTarget(target_id=18, x_um=0.0, y_um=400.0, field=0)
    clipped = settings_for(x_bounds_um=(-250.0, 250.0), y_bounds_um=(-350.0, 350.0))
    candidate = build_hybrid_candidate(
        targets + [extra],
        fields,
        settings=clipped,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    assert candidate.qualified == 18
    assert candidate.provenance.uncovered_target_ids == (18,)
    assert candidate.provenance.x_bounds_um == (-250.0, 250.0)
    assert candidate.provenance.y_bounds_um == (-350.0, 350.0)
    for leg in candidate.legs:
        for x_um, y_um in ((leg.x_um, leg.y_um), (leg.to_x_um, leg.to_y_um)):
            assert -250.0 <= x_um <= 250.0
            assert -350.0 <= y_um <= 350.0
    moving = [leg for leg in candidate.legs if leg.moving]
    assert moving and moving[0].y_um == -350.0 and moving[0].to_y_um == 350.0
    record = candidate.to_record()["provenance"]
    assert isinstance(record, dict)
    assert record["x_bounds_um"] == [-250.0, 250.0]
    assert record["y_bounds_um"] == [-350.0, 350.0]
    score = score_hybrid_row(
        candidate.to_row(),
        targets=targets + [extra],
        fields=fields,
        geometry=clipped.geometry,
        observation=clipped.observation,
    )
    assert score.hours == pytest.approx(candidate.hours)
    # A landing field outside the travel bounds is not selectable.
    narrow_x = settings_for(x_bounds_um=(-250.0, 150.0))
    narrow = build_hybrid_candidate(
        targets,
        fields,
        settings=narrow_x,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    assert narrow.provenance.landing_field_ids == (0,)
    assert sorted(narrow.provenance.uncovered_target_ids) == list(range(12, 18))
    assert narrow.qualified == 12


def test_hybrid_row_rejects_malformed_and_overlapping_rows() -> None:
    fields, targets = sparse_and_dense()
    settings = settings_for()
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    row = candidate.to_row()

    def reject(
        mutator: Callable[[dict[str, Any]], None], match: str | None = None
    ) -> None:
        changed: dict[str, Any] = json.loads(json.dumps(row))
        mutator(changed)
        with pytest.raises(ValueError, match=match):
            score_hybrid_row(
                changed,
                targets=targets,
                fields=fields,
                geometry=settings.geometry,
                observation=settings.observation,
            )

    def set_method(value: dict[str, Any]) -> None:
        value["m"] = 7

    def set_axis(value: dict[str, Any]) -> None:
        value["axis"] = "Y"

    def drop_moving(value: dict[str, Any]) -> None:
        value["legs"] = [leg for leg in value["legs"] if leg[6] == 0]

    def drop_stationary(value: dict[str, Any]) -> None:
        value["legs"] = [leg for leg in value["legs"] if leg[6] > 0]

    def diagonal(value: dict[str, Any]) -> None:
        leg = value["legs"][1]
        leg[4] = leg[2] + 10.0
        leg[5] = leg[3] + 10.0

    def stationary_moves(value: dict[str, Any]) -> None:
        leg = value["legs"][0]
        leg[4] = leg[2] + 1.0

    def overlapping(value: dict[str, Any]) -> None:
        leg = value["legs"][1]
        duration = leg[1] - leg[0]
        leg[0] = value["legs"][0][1] - 0.1
        leg[1] = leg[0] + duration

    def past_time(value: dict[str, Any]) -> None:
        value["time"] = value["legs"][-1][1] - 1.0

    def short_dwell(value: dict[str, Any]) -> None:
        leg = value["legs"][0]
        leg[1] = leg[0] + 0.1

    def bad_distance(value: dict[str, Any]) -> None:
        value["legs"][1][1] = value["legs"][1][0] + 1.0

    def unknown_id(value: dict[str, Any]) -> None:
        value["ids"][0] = 999

    def duplicate_id(value: dict[str, Any]) -> None:
        value["ids"][-1] = value["ids"][0]

    def wrong_qualified(value: dict[str, Any]) -> None:
        value["qualified"] = value["qualified"] - 1

    def wrong_fields(value: dict[str, Any]) -> None:
        value["fields"] = value["fields"] - 1

    def wrong_hours(value: dict[str, Any]) -> None:
        value["hours"] = value["hours"] + 1.0

    def wrong_visits(value: dict[str, Any]) -> None:
        value["minVisits"] = value["minVisits"] + 1

    def bad_columns(value: dict[str, Any]) -> None:
        value["legs"][0] = value["legs"][0][:6]

    def missing_key(value: dict[str, Any]) -> None:
        del value["time"]

    reject(set_method, "method 8")
    reject(set_axis, "axis 'XY'")
    reject(drop_moving, "landing and treadmill legs")
    reject(drop_stationary, "landing and treadmill legs")
    reject(diagonal, "straight")
    reject(stationary_moves, "stationary")
    reject(overlapping, "ordered and non-overlapping")
    reject(past_time, "exceeds row time")
    reject(short_dwell, "shorter than")
    reject(bad_distance, "distance")
    reject(unknown_id, "not a target")
    reject(duplicate_id, "unique")
    reject(wrong_qualified, "qualified")
    reject(wrong_fields, "fields")
    reject(wrong_hours, "hours")
    reject(wrong_visits, "minVisits")
    reject(bad_columns, "seven columns")
    reject(missing_key, "missing")


def test_hybrid_row_rejects_duplicate_landing_and_ambiguous_lane() -> None:
    fields, targets = sparse_and_dense()
    settings = settings_for()
    candidate = build_hybrid_candidate(
        targets,
        fields,
        settings=settings,
        landing_budget=HybridLandingBudget(max_fields=1),
    )
    row: dict[str, Any] = json.loads(json.dumps(candidate.to_row()))

    def reject(changed: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            score_hybrid_row(
                changed,
                targets=targets,
                fields=fields,
                geometry=settings.geometry,
                observation=settings.observation,
            )

    # Duplicate the landing stop at the end of the loop.
    landing = list(row["legs"][0])
    moving = list(row["legs"][1])
    extra_start = moving[1] + 1.5
    row["legs"] = [
        landing,
        moving,
        [extra_start, extra_start + 0.5, *landing[2:6], 0.0],
    ]
    row["time"] = extra_start + 0.5 + 2.0
    row["period"] = row["time"]
    reject(row, "repeats a landing")
    # Two moving legs at the same lane station make target assignment ambiguous.
    row = json.loads(json.dumps(candidate.to_row()))
    moving = list(row["legs"][1])
    second = list(moving)
    second[0] = moving[1] + 1.0
    second[1] = second[0] + moving[1] - moving[0]
    row["legs"] = [row["legs"][0], moving, second]
    row["time"] = second[1] + 2.0
    row["period"] = row["time"]
    reject(row, "multiple treadmill")


def test_settings_and_leg_validation() -> None:
    geometry, observation, transitions = model()
    with pytest.raises(ValueError):
        HybridGeometry(swath_x_um=0.0, swath_y_um=30.0)
    with pytest.raises(ValueError):
        HybridObservation(frames=0, frame_period_s=0.05)
    with pytest.raises(ValueError):
        HybridField(field_id=0, x_um=0.0, y_um=0.0, priority=0.0)
    with pytest.raises(ValueError):
        HybridTarget(target_id=0, x_um=0.0, y_um=0.0, field=0, priority=0.0)
    with pytest.raises(ValueError):
        HybridObservationRecord(0, 0, 0, "other", 0.0, 0.5)
    with pytest.raises(ValueError):
        HybridLeg(0.0, 1.0, 0.0, 0.0, 10.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        HybridLeg(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        HybridLeg(0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 5.0)
    with pytest.raises(ValueError):
        HybridLeg(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        HybridSettings(
            geometry=geometry,
            observation=observation,
            limit_s=30.0,
            speeds=BroomSpeedBrackets(100.0, 200.0),
            transitions=transitions,
            travel_axis="Z",
        )
    with pytest.raises(ValueError):
        HybridSettings(
            geometry=geometry,
            observation=observation,
            limit_s=30.0,
            speeds=BroomSpeedBrackets(100.0, 200.0),
            transitions=transitions,
            scope="Top0",
        )
    with pytest.raises(ValueError):
        HybridSettings(
            geometry=geometry,
            observation=observation,
            limit_s=30.0,
            speeds=BroomSpeedBrackets(100.0, 200.0),
            transitions=transitions,
            max_treadmill_lanes=0,
        )
    with pytest.raises(ValueError):
        HybridSettings(
            geometry=geometry,
            observation=observation,
            limit_s=30.0,
            speeds=BroomSpeedBrackets(100.0, 200.0),
            transitions=transitions,
            x_bounds_um=(10.0, -10.0),
        )
    # Empty or duplicate universes are rejected.
    fields, targets = sparse_and_dense()
    with pytest.raises(ValueError):
        build_hybrid_candidate(
            targets + [targets[0]],
            fields,
            settings=settings_for(),
            landing_budget=HybridLandingBudget(max_fields=1),
        )
    with pytest.raises(ValueError):
        build_hybrid_candidate(
            [HybridTarget(0, 0.0, 0.0, 99)],
            fields,
            settings=settings_for(),
            landing_budget=HybridLandingBudget(max_fields=1),
        )
    with pytest.raises(ValueError):
        build_hybrid_candidate(
            [],
            fields,
            settings=settings_for(),
            landing_budget=HybridLandingBudget(max_fields=1),
        )
