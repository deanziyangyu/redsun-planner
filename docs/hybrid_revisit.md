# Mixed landing and treadmill revisit routes

SPARTA method 8 combines stationary landing bursts with local treadmill lanes
in one ordered, repeated cycle. High-priority fields are visited by landing
bursts; other covered targets are observed while straight, axis-aligned
treadmill lanes sweep past them. Every covered target receives one observation
window per cycle, and every window is scored jointly against the same minimum
observation duration, maximum start-to-start interval and finite horizon.

The calculation lives in `planner.hybrid_revisit` and is re-exported from
`planner`. It opens no device, creates no plan messages and imports no
acquisition host. The model is an axis-aligned swath approximation of the
camera footprint; it does not replace calibrated stage timing or tracking
acceptance on the instrument.

## Model and inputs

| Type | Role |
| --- | --- |
| `HybridGeometry` | Half-extents `swath_x_um`, `swath_y_um` of the stage-position swath. A fixed stage position observes a target inside both half-extents. |
| `HybridObservation` | `frames` and `frame_period_s`; `need_s = frames * frame_period_s` is the scored minimum observation window. |
| `HybridField` | Landing field id, absolute landing position `(x_um, y_um)` and selection `priority`. Fields sharing one cross-axis coordinate form one treadmill lane. |
| `HybridTarget` | Caller target id (for example a peak index), absolute position, owning `field` and utility `priority` (default 1). |
| `BroomSpeedBrackets` | Measured `slow_um_s` imaging speed and `fast_um_s` transfer speed. `effective_slow_um_s` reduces the imaging speed when the swath cannot hold a full window. |
| `LandingTransferCosts` | Calibrated landing-to-landing XY move fit. |
| `RevisitTransitionCosts` | Calibrated lane-to-lane transfer fit from `planner.revisit_cycle`. |
| `HybridTransitionCosts` | Landing-to-landing, treadmill-to-treadmill and mixed transfer estimates. |
| `HybridLandingBudget` | `max_fields` and/or `max_time_s` selection limit for landing fields. |
| `HybridSettings` | Geometry, observation, `limit_s`, speed brackets, transition costs, `travel_axis` (`"Y"` default or `"X"`), horizon (default 3600 s), stroke/window margins, scope label, optional `max_treadmill_lanes`, and optional `x_bounds_um`/`y_bounds_um` stage travel bounds. |

Landing fields are selected explicitly by `landing_field_ids` or in
decreasing `priority` order by `landing_budget` (ties on the lower field id).
A landing field observes the targets assigned to it only when they are inside
its landing swath.

Targets not observed by a selected landing are grouped into treadmill lanes by
the cross-axis coordinate of their field. For the default Y travel axis a lane
holds the stage X fixed at the field X and sweeps Y; for X travel the stage Y is
fixed at the field Y and sweeps X. A target further than the cross-axis swath
from its field's station is left uncovered. Each lane sweeps the minimum span
covering its targets plus one along-axis swath on each side, and the effective
imaging speed keeps a full frame-aligned window inside that visibility
interval.

For Y travel the along-axis swath is `swath_y_um`; for X travel it is
`swath_x_um`. Lanes are ranked by total target priority and selected while the
smallest greedy cycle remains within `limit_s` and the optional lane cap. The
cycle order greedily minimizes transfer time from every possible starting
visit and its reverse direction; the best feasible rotation is chosen by joint
peak-hours, then shorter period.

Optional stage bounds (`x_bounds_um`, `y_bounds_um`) keep legs inside a survey
envelope such as the report's center plus or minus half the survey width. A
landing field outside the bounds is not selectable. A treadmill lane stroke is
clipped to the bounds, and a target whose frame-aligned window no longer fits
inside the clipped stroke is reported in `uncovered_target_ids` rather than
producing an out-of-envelope leg. Candidate construction checks every leg
endpoint against the bounds.

## Transfer costs

- Landing to landing uses `LandingTransferCosts.move_s`.
- Treadmill to treadmill uses `max(minimum_lane_gap_s, treadmill.turn_s(along, cross))`.
- A mixed landing/lane transfer uses `max(minimum_lane_gap_s, landing.move_s)`.
  No mixed transfer was measured. Using the treadmill cross-lane extrapolation
  for an arbitrary landing move would apply a lane-to-lane fit outside its
  calibration, so the mixed estimate is the landing XY fit floored by the
  measured minimum lane gap. Validate mixed transfers on the instrument before
  relying on the modeled period.

## Joint scoring

Each target's window `(start_s, need_s)` is scored with
`score_revisit_cycle` using `cycle_s = period_s`, `observation_s = need_s`,
`revisit_s = limit_s` and `horizon_s`. A landing window starts at its leg's
`start_s`; a treadmill window starts at the first frame-aligned offset whose
full `need_s` duration fits inside the leg's visibility interval.

Aggregates are weighted by target priority. With the default priority 1,
`target_seconds` is the sum of qualified spans and `hours = target_seconds /
3600` is the peak-hours integral used by the revisit report. `qualified`,
`fields`, `minVisits` and `maxVisits` follow the same candidate-row schema as
the other SPARTA methods. Every emitted candidate covers only qualified
windows.

## Route row and provenance

`HybridCandidate.to_row()` emits the row keys expected by the offline revisit
report:

```text
scope, frames, m, axis, limit, period, time, base, qualified, fields, hours,
minVisits, maxVisits, ids, legs
```

For method 8, `axis` is `"XY"`, `base` is 0, `time == period <= limit`, and
`legs` is one active loop of `[start_s, end_s, x_um, y_um, to_x_um, to_y_um,
speed_um_s]` segments. Stationary landing legs have `speed_um_s == 0` and keep
the same start and end position. Moving treadmill legs are straight along
exactly one axis with positive speed. Transfers are gaps between legs; `time`
includes the implicit return from the last leg exit to the first leg entry.
`ids` follows observation order. `to_record()` adds the provenance digest,
stage bounds and per-target windows.

Baseline builders emit method 7 (landing only, axis `"XY"`) and method 5
(treadmill only, axis equal to `travel_axis`) candidates under the same
geometry and limits so methods can be compared on identical targets and scope.

## Construction and comparison

```python
from planner import (
    BroomSpeedBrackets,
    HybridField,
    HybridGeometry,
    HybridLandingBudget,
    HybridObservation,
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
)

settings = HybridSettings(
    geometry=HybridGeometry(swath_x_um=60.0, swath_y_um=30.0),
    observation=HybridObservation(frames=10, frame_period_s=0.05),
    limit_s=30.0,
    speeds=BroomSpeedBrackets(slow_um_s=100.0, fast_um_s=200.0),
    transitions=HybridTransitionCosts(
        landing=LandingTransferCosts(0.3, 0.2, 0.2, 0.002, 0.002),
        treadmill=RevisitTransitionCosts(
            turn_knots=((0.0, 1.0), (200.0, 2.0)),
            included_cross_um=50.0,
            extrapolation_um_s=100.0,
            speed_change_s=0.1,
        ),
        minimum_lane_gap_s=1.0,
    ),
)
fields = [
    HybridField(0, 0.0, 0.0, priority=1.0),
    HybridField(1, 200.0, 0.0, priority=5.0),
]
targets = [
    HybridTarget(0, 0.0, 0.0, 0),
    HybridTarget(1, 200.0, 0.0, 1),
    HybridTarget(2, 200.0, 5.0, 1),
]
hybrid = build_hybrid_candidate(
    targets,
    fields,
    settings=settings,
    landing_budget=HybridLandingBudget(max_fields=1),
)
landing = build_landing_candidate(targets, fields, settings=settings)
treadmill = build_treadmill_candidate(targets, fields, settings=settings)
comparison = compare_candidates((treadmill, hybrid, landing))
assert comparison.winner.method in (7, 8, 5)
score = score_hybrid_row(
    hybrid.to_row(),
    targets=targets,
    fields=fields,
    geometry=settings.geometry,
    observation=settings.observation,
)
assert score.hours == hybrid.hours
```

`score_hybrid_row` validates and rescoring a method 8 row: it rejects a
non-`XY` axis, missing landing or moving legs, diagonal or inconsistent legs,
overlapping or out-of-time legs, unknown targets, repeated landing stops,
ambiguous treadmill lanes, uncovered targets, short landing windows and
declared `qualified`, `fields`, `hours`, `minVisits` or `maxVisits` that differ
from the recomputed values. It uses the same field-based lane assignment as the
builder. Rows produced with other geometry models are not interchangeable with
this scorer; the report's own resolver validates route geometry independently.

`compare_candidates` requires identical target and field universes, scope,
frame observation window, revisit limit and horizon. Ranking is descending
peak-hours, then shorter period, then lower method number, so method 8 is
selected only when it is better than the pure baselines.

## Implemented and planned

Implemented: pure construction of method 5, 7 and 8 candidates, joint scoring,
row round trip, row validation, and comparison/ranking on identical targets.
Covered by hardware-free tests in `tests/test_hybrid_revisit.py`.

Not implemented here: calibrated per-instrument swath rotation or affine
mapping, multi-speed (braking) treadmill segments inside one lane, automatic
optimization of the landing budget, and physical timing or tracking
acceptance. The host owns execution, adapter binding and validation against
live calibration.
