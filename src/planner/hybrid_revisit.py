"""Mixed landing-burst and treadmill revisit cycles (SPARTA method 8).

Method 8 combines two observation modes in one ordered, repeated cycle:

* stationary landing bursts at selected high-priority fields, and
* straight, axis-aligned treadmill lanes for the remaining covered targets.

Each covered target receives one observation window per cycle. Every window is
scored with :func:`planner.revisit_cycle.score_revisit_cycle` against the same
minimum observation duration, maximum start-to-start interval and finite
horizon. A route row emitted here is compatible with the offline revisit report
candidate schema and can be compared against landing-only (method 7) and
treadmill-only (method 5) candidates built from the same targets and fields.

The module is pure calculation: it opens no device, imports no acquisition
host and asserts no controller calibration. Visibility uses an axis-aligned
swath approximation of the camera footprint, and mixed landing/lane transfers
conservatively combine the two measured transfer fits. Physical timing and
tracking validation remain separate host responsibilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import ceil, isclose, isfinite

from .revisit_cycle import RevisitScore, RevisitTransitionCosts, score_revisit_cycle

_TIME_TOLERANCE_S = 1e-4
_DWELL_TOLERANCE_S = 1e-3
_POSITION_TOLERANCE_UM = 1e-3
_LEG_DISTANCE_TOLERANCE_UM = 0.05
_HOURS_TOLERANCE = 1e-3


def _finite(value: object, name: str, *, positive: bool = False) -> float:
    """Return a finite number, rejecting booleans and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive(value: object, name: str) -> float:
    """Return a finite positive number."""
    return _finite(value, name, positive=True)


def _nonnegative(value: object, name: str) -> float:
    """Return a finite nonnegative number."""
    number = _finite(value, name)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    """Return an integer, rejecting booleans and values below ``minimum``."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def _valid_scope(scope: object) -> str:
    """Return a scope label of the form ``All`` or ``TopN``."""
    if not isinstance(scope, str) or not scope:
        raise ValueError("scope must be 'All' or 'TopN'")
    if scope == "All":
        return scope
    if scope.startswith("Top") and scope[3:].isdigit() and int(scope[3:]) > 0:
        return scope
    raise ValueError("scope must be 'All' or 'TopN'")


def _pair(value: object, name: str) -> tuple[float, float]:
    """Return a validated two-coordinate stage position."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be a pair of coordinates")
    first, second = value
    return (_finite(first, f"{name}[0]"), _finite(second, f"{name}[1]"))


def _bounds_pair(value: object, name: str) -> tuple[float, float] | None:
    """Return a validated increasing stage-position bound or ``None``."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be a (low, high) pair or None")
    low = _finite(value[0], f"{name}[0]")
    high = _finite(value[1], f"{name}[1]")
    if low >= high:
        raise ValueError(f"{name} must increase from low to high")
    return (low, high)


def _in_bounds(settings: HybridSettings, x_um: float, y_um: float) -> bool:
    """Return whether a stage position is inside the configured bounds."""
    if settings.x_bounds_um is not None and not (
        settings.x_bounds_um[0] - 1e-9 <= x_um <= settings.x_bounds_um[1] + 1e-9
    ):
        return False
    if settings.y_bounds_um is not None and not (
        settings.y_bounds_um[0] - 1e-9 <= y_um <= settings.y_bounds_um[1] + 1e-9
    ):
        return False
    return True


@dataclass(frozen=True)
class BroomSpeedBrackets:
    """Measured slow imaging and fast transfer stage speeds for methods 5-8.

    ``slow_um_s`` is the imaging speed used while an observation window is
    collected; ``fast_um_s`` is the transfer speed between observation spans.
    The pair is a caller declaration, not a controller calibration.
    """

    slow_um_s: float
    fast_um_s: float

    def __post_init__(self) -> None:
        """Reject nonpositive or inverted speed brackets."""
        object.__setattr__(self, "slow_um_s", _positive(self.slow_um_s, "slow_um_s"))
        object.__setattr__(self, "fast_um_s", _positive(self.fast_um_s, "fast_um_s"))
        if self.fast_um_s + 1e-9 < self.slow_um_s:
            raise ValueError("fast_um_s must be at least slow_um_s")

    def effective_slow_um_s(
        self,
        *,
        swath_along_um: float,
        observation_s: float,
        frame_period_s: float,
        margin_um: float = 0.0,
    ) -> float:
        """Return the imaging speed that keeps a full window inside the swath.

        A target crossing the along-axis swath stays observable for
        ``(2 * swath_along_um - margin_um) / speed`` seconds. A frame-aligned
        window starting no later than one frame after entry needs ``observation_s
        + frame_period_s`` seconds, so the effective speed is the smaller of
        ``slow_um_s`` and that geometric limit.
        """
        swath = _positive(swath_along_um, "swath_along_um")
        margin = _nonnegative(margin_um, "margin_um")
        observation = _positive(observation_s, "observation_s")
        period = _positive(frame_period_s, "frame_period_s")
        width = 2.0 * swath - margin
        if width <= 0:
            raise ValueError("swath_along_um must exceed half of margin_um")
        return min(self.slow_um_s, width / (observation + period))

    def transfer_s(self, length_um: float) -> float:
        """Return travel time for a pure transfer at the fast bracket."""
        return _nonnegative(length_um, "length_um") / self.fast_um_s


@dataclass(frozen=True)
class HybridObservation:
    """Frame count and period of one minimum continuous observation window."""

    frames: int
    frame_period_s: float

    def __post_init__(self) -> None:
        """Reject nonpositive frame declarations."""
        _integer(self.frames, "frames", minimum=1)
        object.__setattr__(
            self, "frame_period_s", _positive(self.frame_period_s, "frame_period_s")
        )

    @property
    def need_s(self) -> float:
        """Minimum observation duration in seconds."""
        return self.frames * self.frame_period_s


@dataclass(frozen=True)
class HybridGeometry:
    """Axis-aligned stage-position swath in which a target stays observable.

    A target at ``(target_x_um, target_y_um)`` is observable while the stage is
    within ``swath_x_um`` in X and ``swath_y_um`` in Y. For a Y treadmill lane
    the stage X is fixed at the lane station; a target is visible only while
    the moving stage Y is within ``swath_y_um`` of the target Y.
    """

    swath_x_um: float
    swath_y_um: float

    def __post_init__(self) -> None:
        """Reject nonpositive swath half-extents."""
        object.__setattr__(self, "swath_x_um", _positive(self.swath_x_um, "swath_x_um"))
        object.__setattr__(self, "swath_y_um", _positive(self.swath_y_um, "swath_y_um"))

    def covers(
        self,
        stage_x_um: float,
        stage_y_um: float,
        target_x_um: float,
        target_y_um: float,
    ) -> bool:
        """Return whether a stationary stage position observes a target."""
        return (
            abs(stage_x_um - target_x_um) <= self.swath_x_um + 1e-9
            and abs(stage_y_um - target_y_um) <= self.swath_y_um + 1e-9
        )


@dataclass(frozen=True)
class HybridField:
    """One landing field with its absolute landing position and priority.

    Higher ``priority`` is preferred when landing fields are selected by a
    budget. Ties break on the lower ``field_id``. Targets assigned to the same
    cross-axis coordinate share one treadmill lane.
    """

    field_id: int
    x_um: float
    y_um: float
    priority: float = 1.0

    def __post_init__(self) -> None:
        """Validate the field identity, position and priority."""
        _integer(self.field_id, "field_id")
        object.__setattr__(self, "x_um", _finite(self.x_um, "x_um"))
        object.__setattr__(self, "y_um", _finite(self.y_um, "y_um"))
        object.__setattr__(self, "priority", _positive(self.priority, "priority"))


@dataclass(frozen=True)
class HybridTarget:
    """One ranked target assigned to a field.

    ``target_id`` is the caller's stable index (for example a peak index).
    ``priority`` is the utility weight of the target in the joint score and in
    landing selection; equal weights reproduce unweighted peak-hours.
    """

    target_id: int
    x_um: float
    y_um: float
    field: int
    priority: float = 1.0

    def __post_init__(self) -> None:
        """Validate the target identity, position, field and priority."""
        _integer(self.target_id, "target_id")
        object.__setattr__(self, "x_um", _finite(self.x_um, "x_um"))
        object.__setattr__(self, "y_um", _finite(self.y_um, "y_um"))
        _integer(self.field, "field")
        object.__setattr__(self, "priority", _positive(self.priority, "priority"))


@dataclass(frozen=True)
class LandingTransferCosts:
    """Measured landing-to-landing XY move fit in seconds.

    The model is ``base_s + x_start_s * [dx > 0] + y_start_s * [dy > 0] +
    x_um_s * dx + y_um_s * dy`` for absolute displacements in micrometres. It
    is a local calibration of short point-to-point moves and does not establish
    long-transfer or acceleration behavior.
    """

    base_s: float
    x_start_s: float
    y_start_s: float
    x_um_s: float
    y_um_s: float

    def __post_init__(self) -> None:
        """Reject negative fit coefficients."""
        for name in ("base_s", "x_start_s", "y_start_s", "x_um_s", "y_um_s"):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), name))

    def move_s(
        self, from_xy_um: tuple[float, float], to_xy_um: tuple[float, float]
    ) -> float:
        """Return the estimated transfer time between two stage positions."""
        from_x, from_y = _pair(from_xy_um, "from_xy_um")
        to_x, to_y = _pair(to_xy_um, "to_xy_um")
        dx = abs(to_x - from_x)
        dy = abs(to_y - from_y)
        return (
            self.base_s
            + (self.x_start_s if dx > 0 else 0.0)
            + (self.y_start_s if dy > 0 else 0.0)
            + self.x_um_s * dx
            + self.y_um_s * dy
        )


@dataclass(frozen=True)
class HybridTransitionCosts:
    """Transfer model for landing stops and treadmill lane endpoints.

    Landing-to-landing transfers use :class:`LandingTransferCosts`.
    Treadmill-to-treadmill transfers use ``max(minimum_lane_gap_s,
    treadmill.turn_s(along, cross))`` as in methods 5 and 6. A mixed transfer
    uses the landing XY move fit floored by ``minimum_lane_gap_s`` because no
    mixed landing/lane transfer was measured. Applying the treadmill cross-lane
    extrapolation to an arbitrary landing move would double count a fit that
    was calibrated for lane-to-lane repositioning; the mixed estimate remains
    an assumption to validate on the instrument.
    """

    landing: LandingTransferCosts
    treadmill: RevisitTransitionCosts
    minimum_lane_gap_s: float

    def __post_init__(self) -> None:
        """Validate the component cost models."""
        if not isinstance(self.landing, LandingTransferCosts):
            raise ValueError("landing must be LandingTransferCosts")
        if not isinstance(self.treadmill, RevisitTransitionCosts):
            raise ValueError("treadmill must be RevisitTransitionCosts")
        object.__setattr__(
            self,
            "minimum_lane_gap_s",
            _nonnegative(self.minimum_lane_gap_s, "minimum_lane_gap_s"),
        )

    def transfer_s(
        self,
        exit_xy_um: tuple[float, float],
        entry_xy_um: tuple[float, float],
        *,
        from_kind: str,
        to_kind: str,
        travel_axis: str,
    ) -> float:
        """Return the estimated gap between two consecutive route legs."""
        if from_kind not in ("landing", "treadmill"):
            raise ValueError("from_kind must be 'landing' or 'treadmill'")
        if to_kind not in ("landing", "treadmill"):
            raise ValueError("to_kind must be 'landing' or 'treadmill'")
        if travel_axis not in ("X", "Y"):
            raise ValueError("travel_axis must be 'X' or 'Y'")
        exit_x, exit_y = _pair(exit_xy_um, "exit_xy_um")
        entry_x, entry_y = _pair(entry_xy_um, "entry_xy_um")
        dx = abs(entry_x - exit_x)
        dy = abs(entry_y - exit_y)
        along, cross = (dy, dx) if travel_axis == "Y" else (dx, dy)
        landing_s = self.landing.move_s((exit_x, exit_y), (entry_x, entry_y))
        if from_kind == "landing" and to_kind == "landing":
            return landing_s
        if from_kind == "treadmill" and to_kind == "treadmill":
            return max(self.minimum_lane_gap_s, self.treadmill.turn_s(along, cross))
        return max(self.minimum_lane_gap_s, landing_s)


@dataclass(frozen=True)
class HybridLandingBudget:
    """Budget that selects landing fields in decreasing priority order.

    At least one limit is required. ``max_fields`` caps the number of landing
    stops. ``max_time_s`` caps the landing-only cycle estimate (dwell plus
    landing-to-landing transfers of the greedy insertion order); it does not
    include treadmill lanes or mixed transfers. The final mixed route is
    always validated against ``HybridSettings.limit_s``.
    """

    max_fields: int | None = None
    max_time_s: float | None = None

    def __post_init__(self) -> None:
        """Reject an empty or invalid budget."""
        if self.max_fields is None and self.max_time_s is None:
            raise ValueError("a landing budget needs max_fields or max_time_s")
        if self.max_fields is not None:
            _integer(self.max_fields, "max_fields", minimum=1)
        if self.max_time_s is not None:
            object.__setattr__(
                self, "max_time_s", _positive(self.max_time_s, "max_time_s")
            )


@dataclass(frozen=True)
class HybridSettings:
    """Shared geometry, observation, limit, speed and transfer configuration.

    Optional ``x_bounds_um`` and ``y_bounds_um`` limit stage travel. Landing
    fields outside the bounds are not selectable and treadmill lane strokes are
    clipped to the bounds; targets whose window no longer fits are reported as
    uncovered instead of producing an out-of-envelope leg.
    """

    geometry: HybridGeometry
    observation: HybridObservation
    limit_s: float
    speeds: BroomSpeedBrackets
    transitions: HybridTransitionCosts
    travel_axis: str = "Y"
    horizon_s: float = 3600.0
    stroke_margin_um: float = 0.0
    window_margin_um: float = 0.0
    scope: str = "All"
    max_treadmill_lanes: int | None = None
    x_bounds_um: tuple[float, float] | None = None
    y_bounds_um: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Validate every shared construction parameter."""
        if not isinstance(self.geometry, HybridGeometry):
            raise ValueError("geometry must be a HybridGeometry")
        if not isinstance(self.observation, HybridObservation):
            raise ValueError("observation must be a HybridObservation")
        if not isinstance(self.speeds, BroomSpeedBrackets):
            raise ValueError("speeds must be BroomSpeedBrackets")
        if not isinstance(self.transitions, HybridTransitionCosts):
            raise ValueError("transitions must be HybridTransitionCosts")
        object.__setattr__(self, "limit_s", _positive(self.limit_s, "limit_s"))
        object.__setattr__(self, "horizon_s", _positive(self.horizon_s, "horizon_s"))
        object.__setattr__(
            self,
            "stroke_margin_um",
            _nonnegative(self.stroke_margin_um, "stroke_margin_um"),
        )
        object.__setattr__(
            self,
            "window_margin_um",
            _nonnegative(self.window_margin_um, "window_margin_um"),
        )
        object.__setattr__(
            self, "x_bounds_um", _bounds_pair(self.x_bounds_um, "x_bounds_um")
        )
        object.__setattr__(
            self, "y_bounds_um", _bounds_pair(self.y_bounds_um, "y_bounds_um")
        )
        if self.travel_axis not in ("X", "Y"):
            raise ValueError("travel_axis must be 'X' or 'Y'")
        object.__setattr__(self, "scope", _valid_scope(self.scope))
        if self.max_treadmill_lanes is not None:
            _integer(self.max_treadmill_lanes, "max_treadmill_lanes", minimum=1)

    @property
    def need_s(self) -> float:
        """Minimum observation duration in seconds."""
        return self.observation.need_s


@dataclass(frozen=True)
class HybridLeg:
    """One timed straight route segment with absolute stage positions."""

    start_s: float
    end_s: float
    x_um: float
    y_um: float
    to_x_um: float
    to_y_um: float
    speed_um_s: float

    def __post_init__(self) -> None:
        """Validate geometry, timing and constant-speed consistency."""
        object.__setattr__(self, "start_s", _nonnegative(self.start_s, "start_s"))
        object.__setattr__(self, "end_s", _finite(self.end_s, "end_s"))
        for name in ("x_um", "y_um", "to_x_um", "to_y_um"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        object.__setattr__(
            self, "speed_um_s", _nonnegative(self.speed_um_s, "speed_um_s")
        )
        if self.end_s <= self.start_s:
            raise ValueError("leg end_s must exceed start_s")
        if self.speed_um_s == 0.0:
            if (self.x_um, self.y_um) != (self.to_x_um, self.to_y_um):
                raise ValueError("a stationary leg must keep its position")
            return
        same_x = self.x_um == self.to_x_um
        same_y = self.y_um == self.to_y_um
        if same_x == same_y:
            raise ValueError("a moving leg must be straight along exactly one axis")
        distance = abs(self.to_x_um - self.x_um) + abs(self.to_y_um - self.y_um)
        expected = self.speed_um_s * (self.end_s - self.start_s)
        tolerance = max(_LEG_DISTANCE_TOLERANCE_UM, 1e-4 * distance)
        if abs(distance - expected) > tolerance:
            raise ValueError("leg distance does not match speed times duration")

    @property
    def stationary(self) -> bool:
        """Return whether the leg is a stationary landing burst."""
        return self.speed_um_s == 0.0

    @property
    def moving(self) -> bool:
        """Return whether the leg is a moving treadmill segment."""
        return self.speed_um_s > 0.0

    @property
    def axis(self) -> str | None:
        """Return ``'X'`` or ``'Y'`` for a moving leg, otherwise ``None``."""
        if not self.moving:
            return None
        return "X" if self.y_um == self.to_y_um else "Y"

    @property
    def duration_s(self) -> float:
        """Return the leg duration in seconds."""
        return self.end_s - self.start_s

    def to_row(self) -> list[float]:
        """Return the seven-column route-row leg."""
        return [
            self.start_s,
            self.end_s,
            self.x_um,
            self.y_um,
            self.to_x_um,
            self.to_y_um,
            self.speed_um_s,
        ]


@dataclass(frozen=True)
class HybridObservationRecord:
    """One target's observation window in one leg.

    ``mode`` is ``"landing"`` for a stationary burst or ``"treadmill"`` for a
    moving lane. ``start_s`` is relative to the start of the repeated cycle and
    ``duration_s`` is the scored observation window.
    """

    target_id: int
    field_id: int
    leg_index: int
    mode: str
    start_s: float
    duration_s: float
    priority: float = 1.0

    def __post_init__(self) -> None:
        """Validate the window record."""
        _integer(self.target_id, "target_id")
        _integer(self.field_id, "field_id")
        _integer(self.leg_index, "leg_index")
        if self.mode not in ("landing", "treadmill"):
            raise ValueError("mode must be 'landing' or 'treadmill'")
        object.__setattr__(self, "start_s", _nonnegative(self.start_s, "start_s"))
        object.__setattr__(self, "duration_s", _positive(self.duration_s, "duration_s"))
        object.__setattr__(self, "priority", _positive(self.priority, "priority"))

    @property
    def end_s(self) -> float:
        """Return the end of the observation window in seconds."""
        return self.start_s + self.duration_s


@dataclass(frozen=True)
class HybridScore:
    """Aggregate joint score of one route's target windows."""

    cycle_s: float
    observation_s: float
    revisit_s: float
    horizon_s: float
    targets: int
    landing_targets: int
    treadmill_targets: int
    fields: int
    qualified: int
    target_seconds: float
    observed_target_seconds: float
    hours: float
    min_gap_s: float
    max_gap_s: float
    min_visits: int
    max_visits: int

    def __post_init__(self) -> None:
        """Validate the aggregate counters and timing."""
        for name in ("cycle_s", "observation_s", "revisit_s", "horizon_s"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for name in (
            "targets",
            "landing_targets",
            "treadmill_targets",
            "fields",
            "qualified",
        ):
            _integer(getattr(self, name), name)
        for name in (
            "target_seconds",
            "observed_target_seconds",
            "hours",
            "min_gap_s",
            "max_gap_s",
        ):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), name))
        for name in ("min_visits", "max_visits"):
            _integer(getattr(self, name), name)
        if self.landing_targets + self.treadmill_targets != self.targets:
            raise ValueError("landing and treadmill target counts must sum to targets")
        if self.qualified > self.targets:
            raise ValueError("qualified cannot exceed targets")
        if self.targets == 0 and (
            self.qualified
            or self.min_visits
            or self.max_visits
            or self.min_gap_s
            or self.max_gap_s
        ):
            raise ValueError("an empty score must have zero counts and gaps")
        if self.min_visits > self.max_visits:
            raise ValueError("min_visits cannot exceed max_visits")
        if self.targets and self.min_gap_s > self.max_gap_s:
            raise ValueError("min_gap_s cannot exceed max_gap_s")
        if not isclose(
            self.hours,
            self.target_seconds / 3600.0,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("hours must equal target_seconds / 3600")


@dataclass(frozen=True)
class HybridProvenance:
    """Construction provenance for one candidate."""

    travel_axis: str
    scope: str
    landing_field_ids: tuple[int, ...]
    treadmill_lane_stations_um: tuple[float, ...]
    landing_budget: HybridLandingBudget | None
    uncovered_target_ids: tuple[int, ...]
    universe_sha256: str
    effective_slow_um_s: float | None = None
    x_bounds_um: tuple[float, float] | None = None
    y_bounds_um: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Validate the provenance record."""
        if self.travel_axis not in ("X", "Y"):
            raise ValueError("travel_axis must be 'X' or 'Y'")
        _valid_scope(self.scope)
        for field_id in self.landing_field_ids:
            _integer(field_id, "landing_field_ids")
        for station in self.treadmill_lane_stations_um:
            _finite(station, "treadmill_lane_stations_um")
        if self.landing_budget is not None and not isinstance(
            self.landing_budget, HybridLandingBudget
        ):
            raise ValueError("landing_budget must be HybridLandingBudget or None")
        for target_id in self.uncovered_target_ids:
            _integer(target_id, "uncovered_target_ids")
        if not isinstance(self.universe_sha256, str) or not self.universe_sha256:
            raise ValueError("universe_sha256 must be a nonempty digest")
        if self.effective_slow_um_s is not None:
            object.__setattr__(
                self,
                "effective_slow_um_s",
                _positive(self.effective_slow_um_s, "effective_slow_um_s"),
            )
        object.__setattr__(
            self, "x_bounds_um", _bounds_pair(self.x_bounds_um, "x_bounds_um")
        )
        object.__setattr__(
            self, "y_bounds_um", _bounds_pair(self.y_bounds_um, "y_bounds_um")
        )


@dataclass(frozen=True)
class HybridCandidate:
    """A validated method 5, 7 or 8 route candidate with scored windows."""

    method: int
    scope: str
    frames: int
    frame_period_s: float
    observation_s: float
    limit_s: float
    period_s: float
    time_s: float
    axis: str
    legs: tuple[HybridLeg, ...]
    observations: tuple[HybridObservationRecord, ...]
    target_ids: tuple[int, ...]
    field_ids: tuple[int, ...]
    scores: tuple[RevisitScore, ...]
    score: HybridScore
    provenance: HybridProvenance

    def __post_init__(self) -> None:
        """Reject internally inconsistent candidates."""
        if type(self.method) is not int or self.method not in (5, 7, 8):
            raise ValueError("method must be 5 (treadmill), 7 (landing) or 8 (hybrid)")
        _valid_scope(self.scope)
        _integer(self.frames, "frames", minimum=1)
        _positive(self.frame_period_s, "frame_period_s")
        _positive(self.observation_s, "observation_s")
        _positive(self.limit_s, "limit_s")
        _positive(self.period_s, "period_s")
        _positive(self.time_s, "time_s")
        if self.time_s > self.period_s + _TIME_TOLERANCE_S:
            raise ValueError("time_s cannot exceed period_s")
        if self.period_s > self.limit_s + _TIME_TOLERANCE_S:
            raise ValueError("period_s cannot exceed limit_s")
        expected_observation = self.frames * self.frame_period_s
        if abs(self.observation_s - expected_observation) > 1e-9 * max(
            1.0, expected_observation
        ):
            raise ValueError("observation_s must equal frames * frame_period_s")
        if self.axis not in ("X", "Y", "XY"):
            raise ValueError("axis must be 'X', 'Y' or 'XY'")
        if not isinstance(self.legs, tuple) or not self.legs:
            raise ValueError("legs must be a nonempty tuple")
        if not all(isinstance(leg, HybridLeg) for leg in self.legs):
            raise ValueError("legs must contain HybridLeg records")
        previous_end = 0.0
        for leg in self.legs:
            if leg.start_s < previous_end - 1e-9:
                raise ValueError("legs must be ordered and non-overlapping")
            previous_end = leg.end_s
        if self.legs[-1].end_s > self.time_s + _TIME_TOLERANCE_S:
            raise ValueError("last leg end exceeds time_s")
        stationary = [leg for leg in self.legs if leg.stationary]
        moving = [leg for leg in self.legs if leg.moving]
        if self.method == 8:
            if self.axis != "XY":
                raise ValueError("method 8 requires axis 'XY'")
            if not stationary or not moving:
                raise ValueError("method 8 requires a landing and a treadmill leg")
        elif self.method == 7:
            if self.axis != "XY" or moving:
                raise ValueError("method 7 requires axis 'XY' and stationary legs only")
        else:
            if self.axis not in ("X", "Y") or stationary:
                raise ValueError(
                    "method 5 requires axis 'X' or 'Y' and moving legs only"
                )
            if any(leg.axis != self.axis for leg in moving):
                raise ValueError("method 5 moving legs must match the route axis")
        if not isinstance(self.observations, tuple) or not isinstance(
            self.scores, tuple
        ):
            raise ValueError("observations and scores must be tuples")
        if not (len(self.observations) == len(self.scores) == len(self.target_ids)):
            raise ValueError("observations, scores and target_ids must align")
        if not self.target_ids or len(set(self.target_ids)) != len(self.target_ids):
            raise ValueError("target_ids must be nonempty and unique")
        if len(set(self.field_ids)) != len(self.field_ids):
            raise ValueError("field_ids must be unique")
        if self.score.targets != len(self.target_ids):
            raise ValueError("score target count differs from target_ids")
        if self.score.qualified != len(self.target_ids):
            raise ValueError("every candidate observation must qualify")
        if self.score.fields != len(self.field_ids):
            raise ValueError("score field count differs from field_ids")
        served_fields: set[int] = set()
        landing_count = 0
        treadmill_count = 0
        previous_leg = -1
        for observation, target_score, target_id in zip(
            self.observations, self.scores, self.target_ids
        ):
            if not isinstance(observation, HybridObservationRecord):
                raise ValueError(
                    "observations must contain HybridObservationRecord records"
                )
            if not isinstance(target_score, RevisitScore):
                raise ValueError("scores must contain RevisitScore records")
            if observation.target_id != target_id:
                raise ValueError("observation target does not match target_ids")
            if not 0 <= observation.leg_index < len(self.legs):
                raise ValueError("observation references an unknown leg")
            if observation.leg_index < previous_leg:
                raise ValueError("observations must follow leg order")
            previous_leg = observation.leg_index
            leg = self.legs[observation.leg_index]
            if observation.mode == "landing":
                if not leg.stationary:
                    raise ValueError("landing observation must reference a landing leg")
                landing_count += 1
            else:
                if not leg.moving:
                    raise ValueError(
                        "treadmill observation must reference a moving leg"
                    )
                treadmill_count += 1
            if (
                observation.start_s < leg.start_s - 1e-9
                or observation.end_s > leg.end_s + 1e-9
            ):
                raise ValueError("observation window must lie inside its leg")
            if not isclose(
                observation.duration_s,
                self.observation_s,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError("observation duration must equal observation_s")
            if not target_score.qualified:
                raise ValueError("every candidate observation must qualify")
            served_fields.add(observation.field_id)
        if served_fields != set(self.field_ids):
            raise ValueError("field_ids must equal the fields of the observations")
        if self.score.landing_targets != landing_count:
            raise ValueError("score landing target count mismatch")
        if self.score.treadmill_targets != treadmill_count:
            raise ValueError("score treadmill target count mismatch")
        weighted_seconds = sum(
            observation.priority * target_score.target_seconds
            for observation, target_score in zip(self.observations, self.scores)
        )
        weighted_observed = sum(
            observation.priority * target_score.observed_target_seconds
            for observation, target_score in zip(self.observations, self.scores)
        )
        if not isclose(
            self.score.target_seconds,
            weighted_seconds,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("score target_seconds does not match observations")
        if not isclose(
            self.score.observed_target_seconds,
            weighted_observed,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "score observed_target_seconds does not match observations"
            )
        visits = [target_score.visits for target_score in self.scores]
        gaps = [target_score.max_gap_s for target_score in self.scores]
        if self.score.min_visits != min(visits) or self.score.max_visits != max(visits):
            raise ValueError("score visit counts do not match observations")
        if self.score.min_gap_s != min(gaps) or self.score.max_gap_s != max(gaps):
            raise ValueError("score gaps do not match observations")
        if not isinstance(self.provenance, HybridProvenance):
            raise ValueError("provenance must be a HybridProvenance")
        if self.provenance.scope != self.scope:
            raise ValueError("provenance scope differs from candidate scope")

    @property
    def qualified(self) -> int:
        """Number of qualified covered targets."""
        return self.score.qualified

    @property
    def fields(self) -> int:
        """Number of distinct fields served."""
        return self.score.fields

    @property
    def hours(self) -> float:
        """Peak-hours utility of the candidate."""
        return self.score.hours

    @property
    def target_seconds(self) -> float:
        """Weighted qualified target-seconds of the candidate."""
        return self.score.target_seconds

    @property
    def observed_target_seconds(self) -> float:
        """Weighted sampled target-seconds of the candidate."""
        return self.score.observed_target_seconds

    @property
    def min_visits(self) -> int:
        """Fewest visits of any covered target."""
        return self.score.min_visits

    @property
    def max_visits(self) -> int:
        """Most visits of any covered target."""
        return self.score.max_visits

    def to_row(self) -> dict[str, object]:
        """Return a route row compatible with the revisit report schema."""
        return {
            "scope": self.scope,
            "frames": self.frames,
            "m": self.method,
            "axis": self.axis,
            "limit": self.limit_s,
            "period": self.period_s,
            "time": self.time_s,
            "base": 0,
            "qualified": self.qualified,
            "fields": self.fields,
            "hours": self.hours,
            "minVisits": self.min_visits,
            "maxVisits": self.max_visits,
            "ids": list(self.target_ids),
            "legs": [leg.to_row() for leg in self.legs],
        }

    def to_record(self) -> dict[str, object]:
        """Return the route row plus explicit construction provenance."""
        return {
            "row": self.to_row(),
            "provenance": {
                "travel_axis": self.provenance.travel_axis,
                "scope": self.provenance.scope,
                "landing_field_ids": list(self.provenance.landing_field_ids),
                "treadmill_lane_stations_um": list(
                    self.provenance.treadmill_lane_stations_um
                ),
                "landing_budget": None
                if self.provenance.landing_budget is None
                else {
                    "max_fields": self.provenance.landing_budget.max_fields,
                    "max_time_s": self.provenance.landing_budget.max_time_s,
                },
                "uncovered_target_ids": list(self.provenance.uncovered_target_ids),
                "universe_sha256": self.provenance.universe_sha256,
                "effective_slow_um_s": self.provenance.effective_slow_um_s,
                "x_bounds_um": None
                if self.provenance.x_bounds_um is None
                else list(self.provenance.x_bounds_um),
                "y_bounds_um": None
                if self.provenance.y_bounds_um is None
                else list(self.provenance.y_bounds_um),
                "observations": [
                    {
                        "target_id": observation.target_id,
                        "field_id": observation.field_id,
                        "leg_index": observation.leg_index,
                        "mode": observation.mode,
                        "start_s": observation.start_s,
                        "duration_s": observation.duration_s,
                        "priority": observation.priority,
                    }
                    for observation in self.observations
                ],
            },
        }


@dataclass(frozen=True)
class HybridComparison:
    """Candidates ranked on one target universe and scoring context.

    Ranking sorts by descending peak-hours, then ascending period and method
    number. A method 8 candidate is selected only when it is at least as good
    as the pure candidates and strictly better on that ordering.
    """

    candidates: tuple[HybridCandidate, ...]
    ranking: tuple[HybridCandidate, ...]

    def __post_init__(self) -> None:
        """Validate that the ranking and scoring context are consistent."""
        if not isinstance(self.candidates, tuple) or not self.candidates:
            raise ValueError("candidates must be a nonempty tuple")
        if not isinstance(self.ranking, tuple) or len(self.ranking) != len(
            self.candidates
        ):
            raise ValueError("ranking must contain every candidate")
        for candidate in self.candidates:
            if not isinstance(candidate, HybridCandidate):
                raise ValueError("candidates must contain HybridCandidate records")
        first = self.candidates[0]
        for candidate in self.candidates[1:]:
            if (
                candidate.provenance.scope != first.provenance.scope
                or candidate.provenance.universe_sha256
                != first.provenance.universe_sha256
            ):
                raise ValueError("candidates must share targets, fields and scope")
            if candidate.frames != first.frames or not isclose(
                candidate.frame_period_s,
                first.frame_period_s,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError("candidates must share the frame observation window")
            for left, right, name in (
                (candidate.observation_s, first.observation_s, "observation_s"),
                (candidate.limit_s, first.limit_s, "limit_s"),
                (candidate.score.horizon_s, first.score.horizon_s, "horizon_s"),
                (candidate.score.revisit_s, first.score.revisit_s, "revisit_s"),
            ):
                if not isclose(left, right, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"candidates must share {name}")
        expected = tuple(
            sorted(
                self.candidates, key=lambda c: (-c.score.hours, c.period_s, c.method)
            )
        )
        if self.ranking != expected:
            raise ValueError("ranking does not match candidate scores")

    @property
    def winner(self) -> HybridCandidate:
        """Best-ranked candidate."""
        return self.ranking[0]

    @property
    def hybrid_selected(self) -> bool:
        """Return whether the best-ranked candidate is method 8."""
        return self.winner.method == 8


@dataclass(frozen=True)
class _Visit:
    """Internal oriented route visit: a landing stop or a directed lane."""

    kind: str
    group_key: tuple[str, float]
    key: tuple[int, float, int]
    entry_xy_um: tuple[float, float]
    exit_xy_um: tuple[float, float]
    duration_s: float
    speed_um_s: float
    field_id: int | None
    lane_station_um: float | None
    targets: tuple[HybridTarget, ...]


@dataclass(frozen=True)
class _LaneGroup:
    """One treadmill lane and its two directed visit orientations."""

    station_um: float
    targets: tuple[HybridTarget, ...]
    visits: tuple[_Visit, _Visit]


@dataclass(frozen=True)
class _Built:
    """Internal result of scoring one ordered cycle."""

    order: tuple[_Visit, ...]
    legs: tuple[HybridLeg, ...]
    observations: tuple[HybridObservationRecord, ...]
    score: HybridScore
    scores: tuple[RevisitScore, ...]
    time_s: float


def _universe(
    targets: Sequence[HybridTarget], fields: Sequence[HybridField]
) -> tuple[tuple[HybridTarget, ...], tuple[HybridField, ...], str]:
    """Validate unique target and field records and return a digest."""
    if not isinstance(targets, Sequence):
        raise ValueError("targets must be a sequence of HybridTarget")
    if not isinstance(fields, Sequence):
        raise ValueError("fields must be a sequence of HybridField")
    target_tuple = tuple(targets)
    field_tuple = tuple(fields)
    if not target_tuple:
        raise ValueError("at least one target is required")
    if not field_tuple:
        raise ValueError("at least one field is required")
    if not all(isinstance(target, HybridTarget) for target in target_tuple):
        raise ValueError("targets must contain HybridTarget records")
    if not all(isinstance(field, HybridField) for field in field_tuple):
        raise ValueError("fields must contain HybridField records")
    target_ids = [target.target_id for target in target_tuple]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("target ids must be unique")
    field_ids = [field.field_id for field in field_tuple]
    if len(set(field_ids)) != len(field_ids):
        raise ValueError("field ids must be unique")
    known_fields = set(field_ids)
    for target in target_tuple:
        if target.field not in known_fields:
            raise ValueError(f"target {target.target_id} references an unknown field")
    payload = {
        "fields": [
            [field.field_id, field.x_um, field.y_um, field.priority]
            for field in sorted(field_tuple, key=lambda item: item.field_id)
        ],
        "targets": [
            [target.target_id, target.x_um, target.y_um, target.field, target.priority]
            for target in sorted(target_tuple, key=lambda item: item.target_id)
        ],
    }
    digest = sha256(
        dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return target_tuple, field_tuple, digest


def _landing_pairs(
    targets: Sequence[HybridTarget],
    fields: Sequence[HybridField],
    settings: HybridSettings,
) -> dict[int, tuple[HybridField, tuple[HybridTarget, ...]]]:
    """Group targets that a landing at each in-bounds field can observe."""
    geometry = settings.geometry
    field_by_id = {field.field_id: field for field in fields}
    by_field: dict[int, list[HybridTarget]] = {}
    for target in targets:
        field = field_by_id[target.field]
        if _in_bounds(settings, field.x_um, field.y_um) and geometry.covers(
            field.x_um, field.y_um, target.x_um, target.y_um
        ):
            by_field.setdefault(field.field_id, []).append(target)
    result: dict[int, tuple[HybridField, tuple[HybridTarget, ...]]] = {}
    for field in fields:
        members = by_field.get(field.field_id)
        if members:
            result[field.field_id] = (
                field,
                tuple(sorted(members, key=lambda item: item.target_id)),
            )
    return result


def _landing_visit(
    field: HybridField,
    targets: tuple[HybridTarget, ...],
    need_s: float,
) -> _Visit:
    """Build a stationary landing visit at one field."""
    position = (field.x_um, field.y_um)
    return _Visit(
        kind="landing",
        group_key=("landing", float(field.field_id)),
        key=(0, float(field.field_id), 0),
        entry_xy_um=position,
        exit_xy_um=position,
        duration_s=need_s,
        speed_um_s=0.0,
        field_id=field.field_id,
        lane_station_um=None,
        targets=targets,
    )


def _gap(settings: HybridSettings, previous: _Visit, following: _Visit) -> float:
    """Return the transfer estimate between two ordered visits."""
    return settings.transitions.transfer_s(
        previous.exit_xy_um,
        following.entry_xy_um,
        from_kind=previous.kind,
        to_kind=following.kind,
        travel_axis=settings.travel_axis,
    )


def _tour_time(order: Sequence[_Visit], settings: HybridSettings) -> float:
    """Return full cycle time including the return transfer."""
    total = sum(visit.duration_s for visit in order)
    for previous, following in zip(order, tuple(order[1:]) + (order[0],)):
        total += _gap(settings, previous, following)
    return total


def _greedy_order(
    start: _Visit, visits: Sequence[_Visit], settings: HybridSettings
) -> list[_Visit]:
    """Build a cyclic visit order with nearest-transfer greedy selection."""
    order = [start]
    visited = {start.group_key}
    group_count = len({visit.group_key for visit in visits})
    while len(visited) < group_count:
        current = order[-1]
        best_key: tuple[float, tuple[int, float, int]] | None = None
        best_visit: _Visit | None = None
        for visit in visits:
            if visit.group_key in visited:
                continue
            key = (_gap(settings, current, visit), visit.key)
            if best_key is None or key < best_key:
                best_key = key
                best_visit = visit
        if best_visit is None:
            break
        order.append(best_visit)
        visited.add(best_visit.group_key)
    return order


def _minimum_greedy_time(visits: Sequence[_Visit], settings: HybridSettings) -> float:
    """Return the shortest greedy cycle time over every starting visit."""
    if not visits:
        return 0.0
    best = float("inf")
    for start in visits:
        time_s = _tour_time(_greedy_order(start, visits, settings), settings)
        if time_s < best:
            best = time_s
    return best


def _assign_times(
    order: Sequence[_Visit], settings: HybridSettings
) -> tuple[tuple[HybridLeg, ...], tuple[float, ...], float]:
    """Turn an ordered visit cycle into timed legs and start offsets."""
    legs: list[HybridLeg] = []
    starts: list[float] = []
    cursor = 0.0
    for index, visit in enumerate(order):
        if index:
            cursor += _gap(settings, order[index - 1], visit)
        starts.append(cursor)
        end = cursor + visit.duration_s
        legs.append(
            HybridLeg(
                start_s=cursor,
                end_s=end,
                x_um=visit.entry_xy_um[0],
                y_um=visit.entry_xy_um[1],
                to_x_um=visit.exit_xy_um[0],
                to_y_um=visit.exit_xy_um[1],
                speed_um_s=visit.speed_um_s,
            )
        )
        cursor = end
    cursor += _gap(settings, order[-1], order[0])
    return tuple(legs), tuple(starts), cursor


def _window_start_offset(
    entry_along_um: float,
    exit_along_um: float,
    speed_um_s: float,
    duration_s: float,
    swath_along_um: float,
    target_along_um: float,
    observation: HybridObservation,
) -> float | None:
    """Return the frame-aligned observation start within one moving leg."""
    if speed_um_s <= 0 or duration_s <= 0:
        return None
    if exit_along_um > entry_along_um:
        tau_enter = (target_along_um - swath_along_um - entry_along_um) / speed_um_s
        tau_leave = (target_along_um + swath_along_um - entry_along_um) / speed_um_s
    elif exit_along_um < entry_along_um:
        tau_enter = (entry_along_um - target_along_um - swath_along_um) / speed_um_s
        tau_leave = (entry_along_um - target_along_um + swath_along_um) / speed_um_s
    else:
        return None
    tau_enter = max(0.0, tau_enter)
    tau_leave = min(duration_s, tau_leave)
    if tau_leave <= tau_enter:
        return None
    period = observation.frame_period_s
    first_frame = ceil(tau_enter / period - 1e-9)
    if first_frame < 0:
        first_frame = 0
    offset = first_frame * period
    if offset + observation.need_s > tau_leave + 1e-9:
        return None
    if offset + observation.need_s > duration_s + 1e-9:
        return None
    return offset


def _leg_window_start(
    leg: HybridLeg,
    target: HybridTarget,
    observation: HybridObservation,
    geometry: HybridGeometry,
) -> float | None:
    """Return the absolute observation start within a moving leg."""
    if leg.axis == "Y":
        offset = _window_start_offset(
            leg.y_um,
            leg.to_y_um,
            leg.speed_um_s,
            leg.duration_s,
            geometry.swath_y_um,
            target.y_um,
            observation,
        )
    elif leg.axis == "X":
        offset = _window_start_offset(
            leg.x_um,
            leg.to_x_um,
            leg.speed_um_s,
            leg.duration_s,
            geometry.swath_x_um,
            target.x_um,
            observation,
        )
    else:
        return None
    return None if offset is None else leg.start_s + offset


def _visit_window_start(
    visit: _Visit,
    leg: HybridLeg,
    target: HybridTarget,
    settings: HybridSettings,
) -> float:
    """Return the absolute observation start for a treadmill visit target."""
    geometry = settings.geometry
    if settings.travel_axis == "Y":
        offset = _window_start_offset(
            visit.entry_xy_um[1],
            visit.exit_xy_um[1],
            visit.speed_um_s,
            visit.duration_s,
            geometry.swath_y_um,
            target.y_um,
            settings.observation,
        )
    else:
        offset = _window_start_offset(
            visit.entry_xy_um[0],
            visit.exit_xy_um[0],
            visit.speed_um_s,
            visit.duration_s,
            geometry.swath_x_um,
            target.x_um,
            settings.observation,
        )
    if offset is None:
        raise ValueError(
            f"treadmill lane cannot deliver a full window for target {target.target_id}"
        )
    return leg.start_s + offset


def _observations_for_order(
    order: Sequence[_Visit],
    legs: Sequence[HybridLeg],
    settings: HybridSettings,
) -> tuple[HybridObservationRecord, ...]:
    """Create one observation record per target in leg execution order."""
    need = settings.need_s
    records: list[HybridObservationRecord] = []
    for leg_index, (visit, leg) in enumerate(zip(order, legs)):
        for target in visit.targets:
            if visit.kind == "landing":
                start = leg.start_s
                mode = "landing"
            else:
                start = _visit_window_start(visit, leg, target, settings)
                mode = "treadmill"
            records.append(
                HybridObservationRecord(
                    target_id=target.target_id,
                    field_id=target.field,
                    leg_index=leg_index,
                    mode=mode,
                    start_s=start,
                    duration_s=need,
                    priority=target.priority,
                )
            )
    return tuple(records)


def _score_observations(
    observations: Sequence[HybridObservationRecord],
    *,
    cycle_s: float,
    observation_s: float,
    revisit_s: float,
    horizon_s: float,
) -> tuple[HybridScore, tuple[RevisitScore, ...]]:
    """Score each target window and aggregate the joint route score."""
    target_scores = tuple(
        score_revisit_cycle(
            [(observation.start_s, observation.duration_s)],
            cycle_s=cycle_s,
            observation_s=observation_s,
            revisit_s=revisit_s,
            horizon_s=horizon_s,
        )
        for observation in observations
    )
    target_seconds = sum(
        observation.priority * score.target_seconds
        for observation, score in zip(observations, target_scores)
    )
    observed_seconds = sum(
        observation.priority * score.observed_target_seconds
        for observation, score in zip(observations, target_scores)
    )
    gaps = [score.max_gap_s for score in target_scores]
    visits = [score.visits for score in target_scores]
    aggregate = HybridScore(
        cycle_s=cycle_s,
        observation_s=observation_s,
        revisit_s=revisit_s,
        horizon_s=horizon_s,
        targets=len(observations),
        landing_targets=sum(1 for item in observations if item.mode == "landing"),
        treadmill_targets=sum(1 for item in observations if item.mode == "treadmill"),
        fields=len({item.field_id for item in observations}),
        qualified=sum(1 for score in target_scores if score.qualified),
        target_seconds=target_seconds,
        observed_target_seconds=observed_seconds,
        hours=target_seconds / 3600.0,
        min_gap_s=min(gaps) if gaps else 0.0,
        max_gap_s=max(gaps) if gaps else 0.0,
        min_visits=min(visits) if visits else 0,
        max_visits=max(visits) if visits else 0,
    )
    return aggregate, target_scores


def _evaluate_order(order: Sequence[_Visit], settings: HybridSettings) -> _Built:
    """Turn one ordered visit cycle into legs, windows and a joint score."""
    legs, starts, time_s = _assign_times(order, settings)
    observations = _observations_for_order(order, legs, settings)
    score, scores = _score_observations(
        observations,
        cycle_s=time_s,
        observation_s=settings.need_s,
        revisit_s=settings.limit_s,
        horizon_s=settings.horizon_s,
    )
    return _Built(
        order=tuple(order),
        legs=legs,
        observations=observations,
        score=score,
        scores=scores,
        time_s=time_s,
    )


def _candidate_key(
    built: _Built,
) -> tuple[float, float, tuple[tuple[int, float, int], ...]]:
    """Return a deterministic ranking key preferring yield, then time."""
    return (
        -round(built.score.hours, 9),
        round(built.time_s, 9),
        tuple(visit.key for visit in built.order),
    )


def _build_from_visits(
    visits: Sequence[_Visit],
    settings: HybridSettings,
    *,
    extra_orders: Sequence[Sequence[_Visit]] = (),
) -> _Built:
    """Select the best feasible scored cycle from greedy and supplied orders."""
    candidate_orders: list[tuple[_Visit, ...]] = [
        tuple(_greedy_order(start, visits, settings)) for start in visits
    ]
    candidate_orders.extend(tuple(order) for order in extra_orders)
    best: _Built | None = None
    best_key: tuple[float, float, tuple[tuple[int, float, int], ...]] | None = None
    for order in candidate_orders:
        time_s = _tour_time(order, settings)
        if time_s > settings.limit_s + _TIME_TOLERANCE_S:
            continue
        built = _evaluate_order(order, settings)
        if built.score.qualified != len(built.observations):
            continue
        key = _candidate_key(built)
        if best_key is None or key < best_key:
            best_key = key
            best = built
    if best is None:
        raise ValueError(
            "no candidate cycle fits limit_s and qualifies every observed target"
        )
    base_order = list(best.order)
    for rotation in range(1, len(base_order)):
        rotated = tuple(base_order[rotation:] + base_order[:rotation])
        if _tour_time(rotated, settings) > settings.limit_s + _TIME_TOLERANCE_S:
            continue
        built = _evaluate_order(rotated, settings)
        if built.score.qualified != len(built.observations):
            continue
        key = _candidate_key(built)
        if best_key is None or key < best_key:
            best_key = key
            best = built
    if best is None:
        raise ValueError("no candidate cycle fits limit_s")
    return best


def _select_landing_fields(
    field_targets: Mapping[int, tuple[HybridField, tuple[HybridTarget, ...]]],
    *,
    max_fields: int | None,
    max_time_s: float | None,
    settings: HybridSettings,
) -> tuple[list[tuple[HybridField, tuple[HybridTarget, ...]]], list[_Visit], float]:
    """Select ranking-ordered landing fields with an insertion-tour estimate."""
    ordered = sorted(
        field_targets.values(), key=lambda pair: (-pair[0].priority, pair[0].field_id)
    )
    selected: list[tuple[HybridField, tuple[HybridTarget, ...]]] = []
    visits: list[_Visit] = []
    tour_time = 0.0
    for field, targets in ordered:
        if max_fields is not None and len(selected) >= max_fields:
            break
        visit = _landing_visit(field, targets, settings.need_s)
        insert_at = 0
        if not visits:
            trial_time = _tour_time((visit,), settings)
        else:
            best_delta: float | None = None
            count = len(visits)
            for position in range(count):
                previous = visits[position - 1]
                following = visits[position]
                delta = (
                    _gap(settings, previous, visit)
                    + _gap(settings, visit, following)
                    - _gap(settings, previous, following)
                )
                if best_delta is None or delta < best_delta - 1e-12:
                    best_delta = delta
                    insert_at = position
            if best_delta is None:
                raise ValueError("landing insertion failed")
            trial_time = tour_time + visit.duration_s + best_delta
        if max_time_s is not None and trial_time > max_time_s + _TIME_TOLERANCE_S:
            continue
        if visits:
            visits.insert(insert_at, visit)
        else:
            visits.append(visit)
        selected.append((field, targets))
        tour_time = trial_time
    return selected, visits, tour_time


def _explicit_landing_pairs(
    landing_field_ids: Sequence[int],
    field_targets: Mapping[int, tuple[HybridField, tuple[HybridTarget, ...]]],
) -> list[tuple[HybridField, tuple[HybridTarget, ...]]]:
    """Resolve an explicit landing field selection."""
    if not isinstance(landing_field_ids, Sequence):
        raise ValueError("landing_field_ids must be a sequence of field ids")
    requested: list[int] = []
    for field_id in landing_field_ids:
        _integer(field_id, "landing_field_ids")
        requested.append(field_id)
    if not requested:
        raise ValueError("landing_field_ids must name at least one field")
    if len(set(requested)) != len(requested):
        raise ValueError("landing_field_ids must not repeat a field")
    pairs: list[tuple[HybridField, tuple[HybridTarget, ...]]] = []
    for field_id in requested:
        pair = field_targets.get(field_id)
        if pair is None:
            raise ValueError(
                f"landing field {field_id} is unknown, out of bounds, or observes no target"
            )
        pairs.append(pair)
    return pairs


def _lane_groups(
    targets: Sequence[HybridTarget],
    field_lookup: Mapping[int, HybridField],
    settings: HybridSettings,
) -> tuple[list[_LaneGroup], list[int]]:
    """Group remaining targets into cross-axis lanes and report misses.

    Lane strokes are clipped to the configured along-axis bounds. A target
    whose frame-aligned window cannot fit inside the clipped stroke is reported
    as a miss and excluded from the lane instead of producing a leg outside the
    stage envelope.
    """
    geometry = settings.geometry
    travel_y = settings.travel_axis == "Y"
    swath_cross = geometry.swath_x_um if travel_y else geometry.swath_y_um
    swath_along = geometry.swath_y_um if travel_y else geometry.swath_x_um
    cross_bounds = settings.x_bounds_um if travel_y else settings.y_bounds_um
    along_bounds = settings.y_bounds_um if travel_y else settings.x_bounds_um
    grouped: dict[float, list[HybridTarget]] = {}
    misses: list[int] = []
    for target in targets:
        field = field_lookup[target.field]
        station = field.x_um if travel_y else field.y_um
        cross = target.x_um if travel_y else target.y_um
        if cross_bounds is not None and not (
            cross_bounds[0] - 1e-9 <= station <= cross_bounds[1] + 1e-9
        ):
            misses.append(target.target_id)
            continue
        if abs(cross - station) > swath_cross + 1e-9:
            misses.append(target.target_id)
            continue
        grouped.setdefault(station, []).append(target)
    speed = settings.speeds.effective_slow_um_s(
        swath_along_um=swath_along,
        observation_s=settings.need_s,
        frame_period_s=settings.observation.frame_period_s,
        margin_um=settings.window_margin_um,
    )
    groups: list[_LaneGroup] = []
    for station in sorted(grouped):
        members = sorted(grouped[station], key=lambda item: item.target_id)
        while members:
            along_values = [
                target.y_um if travel_y else target.x_um for target in members
            ]
            low = min(along_values) - swath_along - settings.stroke_margin_um
            high = max(along_values) + swath_along + settings.stroke_margin_um
            if along_bounds is not None:
                low = max(low, along_bounds[0])
                high = min(high, along_bounds[1])
            if high <= low:
                misses.extend(target.target_id for target in members)
                members = []
                break
            duration = (high - low) / speed
            kept: list[HybridTarget] = []
            for target in members:
                target_along = target.y_um if travel_y else target.x_um
                fits = False
                for direction in (1, -1):
                    entry_along = low if direction > 0 else high
                    exit_along = high if direction > 0 else low
                    if (
                        _window_start_offset(
                            entry_along,
                            exit_along,
                            speed,
                            duration,
                            swath_along,
                            target_along,
                            settings.observation,
                        )
                        is not None
                    ):
                        fits = True
                        break
                if fits:
                    kept.append(target)
                else:
                    misses.append(target.target_id)
            if len(kept) == len(members):
                break
            members = kept
        if not members:
            continue
        final_members = tuple(members)
        along_values = [
            target.y_um if travel_y else target.x_um for target in final_members
        ]
        low = min(along_values) - swath_along - settings.stroke_margin_um
        high = max(along_values) + swath_along + settings.stroke_margin_um
        if along_bounds is not None:
            low = max(low, along_bounds[0])
            high = min(high, along_bounds[1])
        if high <= low:
            misses.extend(target.target_id for target in final_members)
            continue
        duration = (high - low) / speed
        visits: list[_Visit] = []
        for direction in (1, -1):
            if travel_y:
                start_xy = (station, low) if direction > 0 else (station, high)
                end_xy = (station, high) if direction > 0 else (station, low)
            else:
                start_xy = (low, station) if direction > 0 else (high, station)
                end_xy = (high, station) if direction > 0 else (low, station)
            visits.append(
                _Visit(
                    kind="treadmill",
                    group_key=("treadmill", station),
                    key=(1, station, direction),
                    entry_xy_um=start_xy,
                    exit_xy_um=end_xy,
                    duration_s=duration,
                    speed_um_s=speed,
                    field_id=None,
                    lane_station_um=station,
                    targets=final_members,
                )
            )
        groups.append(
            _LaneGroup(
                station_um=station,
                targets=final_members,
                visits=(visits[0], visits[1]),
            )
        )
    return groups, misses


def _select_lanes(
    groups: Sequence[_LaneGroup],
    *,
    base_visits: Sequence[_Visit],
    settings: HybridSettings,
) -> list[_LaneGroup]:
    """Select ranked lanes while keeping the smallest greedy cycle in budget."""
    ranked = sorted(
        groups,
        key=lambda group: (
            -sum(target.priority for target in group.targets),
            -len(group.targets),
            group.station_um,
        ),
    )
    selected: list[_LaneGroup] = []
    selected_visits: list[_Visit] = []
    for group in ranked:
        if (
            settings.max_treadmill_lanes is not None
            and len(selected) >= settings.max_treadmill_lanes
        ):
            break
        trial = list(base_visits) + selected_visits + [group.visits[0], group.visits[1]]
        if _minimum_greedy_time(trial, settings) > settings.limit_s + _TIME_TOLERANCE_S:
            continue
        selected.append(group)
        selected_visits.extend(group.visits)
    return selected


def _provenance(
    *,
    settings: HybridSettings,
    order: Sequence[_Visit],
    targets: Sequence[HybridTarget],
    observations: Sequence[HybridObservationRecord],
    digest: str,
    landing_budget: HybridLandingBudget | None,
    effective_slow_um_s: float | None,
) -> HybridProvenance:
    """Build construction provenance for one candidate."""
    observed_ids = {observation.target_id for observation in observations}
    return HybridProvenance(
        travel_axis=settings.travel_axis,
        scope=settings.scope,
        landing_field_ids=tuple(
            visit.field_id
            for visit in order
            if visit.kind == "landing" and visit.field_id is not None
        ),
        treadmill_lane_stations_um=tuple(
            visit.lane_station_um
            for visit in order
            if visit.kind == "treadmill" and visit.lane_station_um is not None
        ),
        landing_budget=landing_budget,
        uncovered_target_ids=tuple(
            sorted(
                target.target_id
                for target in targets
                if target.target_id not in observed_ids
            )
        ),
        universe_sha256=digest,
        effective_slow_um_s=effective_slow_um_s,
        x_bounds_um=settings.x_bounds_um,
        y_bounds_um=settings.y_bounds_um,
    )


def _candidate_from_built(
    built: _Built,
    *,
    method: int,
    axis: str,
    settings: HybridSettings,
    targets: Sequence[HybridTarget],
    digest: str,
    landing_budget: HybridLandingBudget | None,
) -> HybridCandidate:
    """Assemble a validated candidate from a scored build."""
    observations = built.observations
    target_ids = tuple(observation.target_id for observation in observations)
    field_ids = tuple(sorted({observation.field_id for observation in observations}))
    moving_speeds = {leg.speed_um_s for leg in built.legs if leg.moving}
    effective_slow = None if not moving_speeds else max(moving_speeds)
    for leg in built.legs:
        for x_um, y_um in (
            (leg.x_um, leg.y_um),
            (leg.to_x_um, leg.to_y_um),
        ):
            if not _in_bounds(settings, x_um, y_um):
                raise ValueError("route leg lies outside the configured stage bounds")
    provenance = _provenance(
        settings=settings,
        order=built.order,
        targets=targets,
        observations=observations,
        digest=digest,
        landing_budget=landing_budget,
        effective_slow_um_s=effective_slow,
    )
    return HybridCandidate(
        method=method,
        scope=settings.scope,
        frames=settings.observation.frames,
        frame_period_s=settings.observation.frame_period_s,
        observation_s=settings.observation.need_s,
        limit_s=settings.limit_s,
        period_s=built.time_s,
        time_s=built.time_s,
        axis=axis,
        legs=built.legs,
        observations=observations,
        target_ids=target_ids,
        field_ids=field_ids,
        scores=built.scores,
        score=built.score,
        provenance=provenance,
    )


def build_hybrid_candidate(
    targets: Sequence[HybridTarget],
    fields: Sequence[HybridField],
    *,
    settings: HybridSettings,
    landing_budget: HybridLandingBudget | None = None,
    landing_field_ids: Sequence[int] | None = None,
) -> HybridCandidate:
    """Construct a method 8 mixed landing-plus-treadmill route candidate.

    Select landing fields explicitly or with ``landing_budget``, cover every
    target that the selected landing stops observe with a stationary burst,
    and cover the remaining cross-axis-visible targets with the treadmill lanes
    that fit the cycle limit. Lanes are ranked by total target priority.
    Exactly one of ``landing_budget`` and ``landing_field_ids`` must be given.
    A candidate needs at least one landing stop and one treadmill lane.
    """
    if not isinstance(settings, HybridSettings):
        raise ValueError("settings must be a HybridSettings")
    if (landing_budget is None) == (landing_field_ids is None):
        raise ValueError("supply exactly one of landing_budget or landing_field_ids")
    if landing_budget is not None and not isinstance(
        landing_budget, HybridLandingBudget
    ):
        raise ValueError("landing_budget must be a HybridLandingBudget")
    target_tuple, field_tuple, digest = _universe(targets, fields)
    field_lookup = {field.field_id: field for field in field_tuple}
    field_targets = _landing_pairs(target_tuple, field_tuple, settings)
    if landing_field_ids is not None:
        pairs = _explicit_landing_pairs(landing_field_ids, field_targets)
    else:
        assert landing_budget is not None
        pairs, _, _ = _select_landing_fields(
            field_targets,
            max_fields=landing_budget.max_fields,
            max_time_s=landing_budget.max_time_s,
            settings=settings,
        )
    if not pairs:
        raise ValueError("the landing selection observes no target")
    landing_visits = [
        _landing_visit(field, members, settings.need_s) for field, members in pairs
    ]
    if (
        _minimum_greedy_time(landing_visits, settings)
        > settings.limit_s + _TIME_TOLERANCE_S
    ):
        raise ValueError("the landing selection alone exceeds limit_s")
    landed_ids = {target.target_id for _, members in pairs for target in members}
    remaining = [
        target for target in target_tuple if target.target_id not in landed_ids
    ]
    groups, _ = _lane_groups(remaining, field_lookup, settings)
    if not groups:
        raise ValueError("the landing selection leaves no target for a treadmill lane")
    selected = _select_lanes(groups, base_visits=landing_visits, settings=settings)
    if not selected:
        raise ValueError("no treadmill lane fits after the landing selection")
    lane_visits = [visit for group in selected for visit in group.visits]
    built = _build_from_visits(landing_visits + lane_visits, settings)
    candidate = _candidate_from_built(
        built,
        method=8,
        axis="XY",
        settings=settings,
        targets=target_tuple,
        digest=digest,
        landing_budget=landing_budget,
    )
    if not any(leg.stationary for leg in candidate.legs) or not any(
        leg.moving for leg in candidate.legs
    ):
        raise ValueError("hybrid candidate must contain landing and treadmill legs")
    return candidate


def build_landing_candidate(
    targets: Sequence[HybridTarget],
    fields: Sequence[HybridField],
    *,
    settings: HybridSettings,
    landing_budget: HybridLandingBudget | None = None,
    landing_field_ids: Sequence[int] | None = None,
) -> HybridCandidate:
    """Construct a method 7 landing-only baseline on the same targets.

    With neither a budget nor explicit field ids, fields are selected in
    decreasing priority order while the landing cycle remains within
    ``settings.limit_s``. Explicit selections that do not fit the limit are
    rejected.
    """
    if not isinstance(settings, HybridSettings):
        raise ValueError("settings must be a HybridSettings")
    if landing_budget is not None and landing_field_ids is not None:
        raise ValueError("supply at most one of landing_budget or landing_field_ids")
    if landing_budget is not None and not isinstance(
        landing_budget, HybridLandingBudget
    ):
        raise ValueError("landing_budget must be a HybridLandingBudget")
    target_tuple, field_tuple, digest = _universe(targets, fields)
    field_targets = _landing_pairs(target_tuple, field_tuple, settings)
    extra_orders: list[list[_Visit]] = []
    if landing_field_ids is not None:
        pairs = _explicit_landing_pairs(landing_field_ids, field_targets)
    else:
        max_fields = None if landing_budget is None else landing_budget.max_fields
        max_time_s = (
            settings.limit_s if landing_budget is None else landing_budget.max_time_s
        )
        pairs, insertion, _ = _select_landing_fields(
            field_targets,
            max_fields=max_fields,
            max_time_s=max_time_s,
            settings=settings,
        )
        if insertion:
            extra_orders.append(insertion)
    if not pairs:
        raise ValueError("the landing selection observes no target")
    visits = [
        _landing_visit(field, members, settings.need_s) for field, members in pairs
    ]
    built = _build_from_visits(visits, settings, extra_orders=extra_orders)
    return _candidate_from_built(
        built,
        method=7,
        axis="XY",
        settings=settings,
        targets=target_tuple,
        digest=digest,
        landing_budget=landing_budget,
    )


def build_treadmill_candidate(
    targets: Sequence[HybridTarget],
    fields: Sequence[HybridField],
    *,
    settings: HybridSettings,
) -> HybridCandidate:
    """Construct a method 5 treadmill-only baseline on the same targets.

    Lanes are ranked by total target priority and selected while the smallest
    greedy cycle remains within ``settings.limit_s`` and the optional
    ``max_treadmill_lanes`` cap.
    """
    if not isinstance(settings, HybridSettings):
        raise ValueError("settings must be a HybridSettings")
    target_tuple, field_tuple, digest = _universe(targets, fields)
    field_lookup = {field.field_id: field for field in field_tuple}
    groups, _ = _lane_groups(target_tuple, field_lookup, settings)
    if not groups:
        raise ValueError("no target is visible from any treadmill lane")
    selected = _select_lanes(groups, base_visits=(), settings=settings)
    if not selected:
        raise ValueError("no treadmill lane fits within limit_s")
    visits = [visit for group in selected for visit in group.visits]
    built = _build_from_visits(visits, settings)
    return _candidate_from_built(
        built,
        method=5,
        axis=settings.travel_axis,
        settings=settings,
        targets=target_tuple,
        digest=digest,
        landing_budget=None,
    )


def compare_candidates(candidates: Sequence[HybridCandidate]) -> HybridComparison:
    """Rank candidates built on identical targets, fields and limits.

    Candidates must share ``scope``, target universe, frame observation window,
    maximum revisit interval and horizon. The winner is the candidate with the
    most peak-hours, breaking ties on shorter period and then lower method
    number, so method 8 is selected only when it is actually better.
    """
    if not isinstance(candidates, Sequence):
        raise ValueError("candidates must be a sequence of HybridCandidate")
    items = tuple(candidates)
    if not items:
        raise ValueError("at least one candidate is required")
    if not all(isinstance(item, HybridCandidate) for item in items):
        raise ValueError("candidates must contain HybridCandidate records")
    ranking = tuple(
        sorted(
            items,
            key=lambda candidate: (
                -candidate.score.hours,
                candidate.period_s,
                candidate.method,
            ),
        )
    )
    return HybridComparison(candidates=items, ranking=ranking)


def _row_value(row: Mapping[str, object], key: str) -> object:
    """Return a required row value."""
    if key not in row:
        raise ValueError(f"route row is missing {key!r}")
    return row[key]


def _row_float(row: Mapping[str, object], key: str, *, positive: bool = False) -> float:
    """Return a finite row field."""
    return _finite(_row_value(row, key), key, positive=positive)


def _row_int(row: Mapping[str, object], key: str, *, minimum: int = 0) -> int:
    """Return an integer row field."""
    return _integer(_row_value(row, key), key, minimum=minimum)


def score_hybrid_row(
    row: Mapping[str, object],
    *,
    targets: Sequence[HybridTarget],
    fields: Sequence[HybridField],
    geometry: HybridGeometry,
    observation: HybridObservation,
    horizon_s: float = 3600.0,
) -> HybridScore:
    """Validate and jointly score one method 8 route row.

    The row must use axis ``"XY"``, one ordered loop of legs within the cycle,
    at least one stationary landing leg and one straight moving treadmill leg.
    Target assignment follows the construction rules: a target in a field with
    a stationary landing stop is observed by that stop when it is inside the
    landing swath; otherwise it is observed by the single moving leg at its
    field's cross-axis lane station. Declared ``qualified``, ``fields``,
    ``hours``, ``minVisits`` and ``maxVisits`` must match the recomputed
    values. Rows are scored under this planner's swath and lane model.
    """
    if not isinstance(row, Mapping):
        raise ValueError("row must be a mapping")
    if not isinstance(geometry, HybridGeometry):
        raise ValueError("geometry must be a HybridGeometry")
    if not isinstance(observation, HybridObservation):
        raise ValueError("observation must be a HybridObservation")
    horizon = _positive(horizon_s, "horizon_s")
    target_tuple, field_tuple, _ = _universe(targets, fields)
    target_lookup = {target.target_id: target for target in target_tuple}
    field_lookup = {field.field_id: field for field in field_tuple}
    method = _row_int(row, "m")
    if method != 8:
        raise ValueError("score_hybrid_row accepts method 8 route rows only")
    if _row_value(row, "axis") != "XY":
        raise ValueError("method 8 route row must use axis 'XY'")
    _valid_scope(_row_value(row, "scope"))
    frames = _row_int(row, "frames", minimum=1)
    if frames != observation.frames:
        raise ValueError("row frames differ from the supplied observation")
    time_s = _row_float(row, "time", positive=True)
    period_s = _row_float(row, "period", positive=True)
    limit_s = _row_float(row, "limit", positive=True)
    if time_s > period_s + _TIME_TOLERANCE_S:
        raise ValueError("row time cannot exceed period")
    if period_s > limit_s + _TIME_TOLERANCE_S:
        raise ValueError("row period cannot exceed limit")
    raw_ids = _row_value(row, "ids")
    if isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Sequence):
        raise ValueError("row ids must be a sequence")
    ids: list[int] = []
    for value in raw_ids:
        ids.append(_integer(value, "ids"))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("row ids must be nonempty and unique")
    raw_legs = _row_value(row, "legs")
    if (
        isinstance(raw_legs, (str, bytes))
        or not isinstance(raw_legs, Sequence)
        or not raw_legs
    ):
        raise ValueError("row legs must be a nonempty sequence")
    legs: list[HybridLeg] = []
    for raw_leg in raw_legs:
        if (
            isinstance(raw_leg, (str, bytes))
            or not isinstance(raw_leg, Sequence)
            or len(raw_leg) != 7
        ):
            raise ValueError("each route leg must contain seven columns")
        start, end, x, y, u, v, speed = raw_leg
        legs.append(
            HybridLeg(
                start_s=_finite(start, "leg start_s"),
                end_s=_finite(end, "leg end_s"),
                x_um=_finite(x, "leg x_um"),
                y_um=_finite(y, "leg y_um"),
                to_x_um=_finite(u, "leg to_x_um"),
                to_y_um=_finite(v, "leg to_y_um"),
                speed_um_s=_finite(speed, "leg speed_um_s"),
            )
        )
    previous_end = 0.0
    for leg in legs:
        if leg.start_s < previous_end - 1e-9:
            raise ValueError("route legs must be ordered and non-overlapping")
        previous_end = leg.end_s
    if legs[-1].end_s > time_s + _TIME_TOLERANCE_S:
        raise ValueError("last leg exceeds row time")
    stationary = [index for index, leg in enumerate(legs) if leg.stationary]
    moving = [index for index, leg in enumerate(legs) if leg.moving]
    if not stationary or not moving:
        raise ValueError("method 8 route requires landing and treadmill legs")
    landing_leg_by_field: dict[int, int] = {}
    for index in stationary:
        leg = legs[index]
        matches = [
            field
            for field in field_tuple
            if abs(field.x_um - leg.x_um) <= _POSITION_TOLERANCE_UM
            and abs(field.y_um - leg.y_um) <= _POSITION_TOLERANCE_UM
        ]
        if len(matches) != 1:
            raise ValueError("stationary leg does not match exactly one field")
        field_id = matches[0].field_id
        if field_id in landing_leg_by_field:
            raise ValueError("route repeats a landing stop for one field")
        if leg.duration_s + _DWELL_TOLERANCE_S < observation.need_s:
            raise ValueError("landing leg is shorter than the requested frame window")
        landing_leg_by_field[field_id] = index
    observations: list[HybridObservationRecord] = []
    for target_id in ids:
        target = target_lookup.get(target_id)
        if target is None:
            raise ValueError(f"row id {target_id} is not a target in the universe")
        field = field_lookup[target.field]
        if field.field_id in landing_leg_by_field and geometry.covers(
            field.x_um, field.y_um, target.x_um, target.y_um
        ):
            leg_index = landing_leg_by_field[field.field_id]
            leg = legs[leg_index]
            start_s = leg.start_s
            mode = "landing"
        else:
            candidates: list[tuple[int, HybridLeg]] = []
            for index in moving:
                leg = legs[index]
                if leg.axis == "Y":
                    if abs(leg.x_um - field.x_um) > _POSITION_TOLERANCE_UM:
                        continue
                    if abs(target.x_um - leg.x_um) > geometry.swath_x_um + 1e-9:
                        continue
                else:
                    if abs(leg.y_um - field.y_um) > _POSITION_TOLERANCE_UM:
                        continue
                    if abs(target.y_um - leg.y_um) > geometry.swath_y_um + 1e-9:
                        continue
                candidates.append((index, leg))
            if not candidates:
                raise ValueError(
                    f"target {target_id} is not covered by a landing or treadmill leg"
                )
            if len(candidates) > 1:
                raise ValueError(
                    f"target {target_id} is covered by multiple treadmill legs"
                )
            leg_index, leg = candidates[0]
            window_start = _leg_window_start(leg, target, observation, geometry)
            if window_start is None:
                raise ValueError(
                    f"treadmill leg cannot deliver a full window for target {target_id}"
                )
            start_s = window_start
            mode = "treadmill"
        observations.append(
            HybridObservationRecord(
                target_id=target_id,
                field_id=target.field,
                leg_index=leg_index,
                mode=mode,
                start_s=start_s,
                duration_s=observation.need_s,
                priority=target.priority,
            )
        )
    score, _ = _score_observations(
        observations,
        cycle_s=period_s,
        observation_s=observation.need_s,
        revisit_s=limit_s,
        horizon_s=horizon,
    )
    if score.qualified != len(observations):
        raise ValueError("row contains an unqualified observation window")
    if _row_int(row, "qualified") != score.qualified:
        raise ValueError("row qualified differs from the recomputed score")
    if _row_int(row, "fields") != score.fields:
        raise ValueError("row fields differs from the recomputed score")
    if _row_int(row, "minVisits") != score.min_visits:
        raise ValueError("row minVisits differs from the recomputed score")
    if _row_int(row, "maxVisits") != score.max_visits:
        raise ValueError("row maxVisits differs from the recomputed score")
    declared_hours = _row_float(row, "hours", positive=True)
    tolerance = _HOURS_TOLERANCE + 1e-6 * abs(score.hours)
    if abs(declared_hours - score.hours) > tolerance:
        raise ValueError("row hours differs from the recomputed score")
    return score


__all__ = [
    "BroomSpeedBrackets",
    "HybridCandidate",
    "HybridComparison",
    "HybridField",
    "HybridGeometry",
    "HybridLandingBudget",
    "HybridLeg",
    "HybridObservation",
    "HybridObservationRecord",
    "HybridProvenance",
    "HybridScore",
    "HybridSettings",
    "HybridTarget",
    "HybridTransitionCosts",
    "LandingTransferCosts",
    "build_hybrid_candidate",
    "build_landing_candidate",
    "build_treadmill_candidate",
    "compare_candidates",
    "score_hybrid_row",
]
