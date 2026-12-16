"""Score recurring observation windows independently of the motion controller."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def _seconds(value: float, *, zero: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        raise ValueError("expected finite positive seconds or a zero start")


@dataclass(frozen=True)
class RevisitScore:
    """Summarize one target or a co-observed group over a finite horizon."""

    max_gap_s: float
    visits: int
    target_seconds: float
    observed_target_seconds: float

    def __post_init__(self) -> None:
        """Reject invalid durations and counts."""
        _seconds(self.max_gap_s)
        _seconds(self.target_seconds, zero=True)
        _seconds(self.observed_target_seconds, zero=True)
        if type(self.visits) is not int or self.visits < 0:
            raise ValueError("visits must be a nonnegative integer")

    @property
    def qualified(self) -> bool:
        """Return whether this target has a compliant time series."""
        return self.target_seconds > 0


def score_revisit_cycle(
    windows_s: Sequence[tuple[float, float]],
    *,
    cycle_s: float,
    observation_s: float,
    revisit_s: float,
    horizon_s: float,
    targets: int = 1,
) -> RevisitScore:
    """Integrate qualified target count over a repeated route.

    Each ordered pair is (start offset, available duration) in seconds.
    Count one minimum-duration observation per eligible window. Require
    every cyclic start gap, including the return leg, to meet the maximum
    interval. Credit the span from first start to last completed observation
    only with at least two visits. Report sampled time separately. Supply
    each distinct target once, grouping only identical observation windows.
    """
    for value in (cycle_s, observation_s, revisit_s, horizon_s):
        _seconds(value)
    if type(targets) is not int or targets <= 0:
        raise ValueError("targets must be a positive integer")
    starts: list[float] = []
    end = 0.0
    for start, duration in windows_s:
        _seconds(start, zero=True)
        _seconds(duration)
        if start < end - 1e-9 or start + duration > cycle_s + 1e-9:
            raise ValueError("windows must be ordered, disjoint and inside the cycle")
        end = start + duration
        if duration + 1e-9 >= observation_s:
            starts.append(start)
    if not starts:
        return RevisitScore(cycle_s, 0, 0.0, 0.0)
    gap = max(b - a for a, b in zip(starts, starts[1:] + [cycle_s + starts[0]]))
    visits = 0
    last = 0.0
    for start in starts:
        count = max(0, 1 + floor((horizon_s - start - observation_s + 1e-9) / cycle_s))
        visits += count
        if count:
            last = max(last, start + (count - 1) * cycle_s + observation_s)
    span = last - starts[0] if visits >= 2 and gap <= revisit_s + 1e-9 else 0.0
    return RevisitScore(gap, visits, targets * span, targets * visits * observation_s)


def prediction_radius_um(
    *,
    frames: int,
    frame_period_s: float,
    gap_s: float,
    localization_um: float,
    registration_um: float,
    diffusion_um2_s: float,
    velocity_error_um_s: float,
) -> float:
    """Estimate a 95 percent radial search gate after a track segment.

    Assume isotropic Gaussian errors, an endpoint velocity estimate and
    independent displacement noise over the gap from last to next sample.
    Include covariance between the last localization and velocity estimate.
    This sensitivity model does not resolve track identities.
    """
    if type(frames) is not int or frames < 2:
        raise ValueError("motion prediction requires at least two observations")
    _seconds(frame_period_s)
    for value in (
        gap_s,
        localization_um,
        registration_um,
        diffusion_um2_s,
        velocity_error_um_s,
    ):
        _seconds(value, zero=True)
    span = (frames - 1) * frame_period_s
    ratio = gap_s / span
    variance = (
        localization_um**2 * (1 + (1 + ratio) ** 2 + ratio**2)
        + registration_um**2
        + 2 * diffusion_um2_s * gap_s * (1 + ratio)
        + (velocity_error_um_s * gap_s) ** 2
    )
    return float((5.991464547 * variance) ** 0.5)


@dataclass(frozen=True)
class RevisitTransitionCosts:
    """Calibrated lane transfers and effective stop costs in seconds.

    Knots map absolute along-axis displacement in micrometres to measured
    receipt-to-receipt dead time. Linear interpolation includes the normal
    cross-lane step. Only excess cross travel and beyond-range along travel
    use the specified extrapolation speed. Supply separate fits per axis.
    """

    turn_knots: tuple[tuple[float, float], ...]
    included_cross_um: float
    extrapolation_um_s: float
    speed_change_s: float

    def __post_init__(self) -> None:
        """Require a nonnegative increasing distance axis starting at zero."""
        _seconds(self.included_cross_um, zero=True)
        _seconds(self.extrapolation_um_s)
        _seconds(self.speed_change_s, zero=True)
        if not self.turn_knots or self.turn_knots[0][0] != 0:
            raise ValueError("turn knots must begin at zero")
        last = -1.0
        for distance, seconds in self.turn_knots:
            _seconds(distance, zero=True)
            _seconds(seconds, zero=True)
            if distance <= last:
                raise ValueError("turn distances must increase")
            last = distance

    def turn_s(self, along_um: float, cross_um: float) -> float:
        """Estimate the transfer between absolute lane endpoints."""
        _seconds(along_um, zero=True)
        _seconds(cross_um, zero=True)
        extra = max(0.0, cross_um - self.included_cross_um) / self.extrapolation_um_s
        x0, t0 = self.turn_knots[0]
        for x, t in self.turn_knots[1:]:
            if along_um <= x:
                return extra + t0 + (t - t0) * (along_um - x0) / (x - x0)
            x0, t0 = x, t
        return extra + t0 + (along_um - x0) / self.extrapolation_um_s

    def gap_saving_s(
        self, length_um: float, slow_um_s: float, fast_um_s: float
    ) -> float:
        """Return net time saved after both speed changes, negative for a loss."""
        _seconds(length_um, zero=True)
        _seconds(slow_um_s)
        _seconds(fast_um_s)
        if fast_um_s <= slow_um_s:
            raise ValueError("fast speed must exceed slow speed")
        return length_um * (1 / slow_um_s - 1 / fast_um_s) - 2 * self.speed_change_s
