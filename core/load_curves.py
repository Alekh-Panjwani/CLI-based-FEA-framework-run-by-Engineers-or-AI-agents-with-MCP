"""Load curves: the factor by which a nominal load is multiplied at each time of a load history.

A pure module of times and factors. From the pipeline it imports only core.logging_setup
(PipelineError): nothing here meshes, solves, tags, views or reads a run.

PUBLIC NAMES
    curve_from_spec(spec) -> Curve      spec = {"shape": <one of SHAPES>, <the shape's parameters>}
    Curve.factor(t)                     the factor at time t (t >= 0)
    Curve.corners_and_peaks(duration)   the curve's corners and peaks c with 0 < c <= duration, sorted
    Curve.shape, Curve.parameters       the shape name; the parameters as read, defaults filled in
    read_csv_points(path)               the (time, factor) points of a CSV file
    output_times(duration, count, curves)   the output times of a history
    sample(curve, times)                [(t, factor(t)), ...] at strictly increasing times >= 0
    MAX_TABLE_POINTS, MAX_OUTPUT_TIMES, MAX_CANDIDATE_TIMES, MERGE_REL_TOL, SHAPES, BRANCHES,
    LoadCurveError

SHAPES AND PARAMETERS (a parameter without a default must be given; times are in the history's
own unit, factors have no unit)
    table        points [[t, f], ...] OR csv (the path of a CSV file), not both. Linear between
                 points; before the first point its factor, after the last point its factor.
    ramp         start=0, end, value=1, smooth=false. 0 up to start, value from end on; between
                 them linear, or with smooth true value * x^3 (10 - 15 x + 6 x^2),
                 x = (t - start) / (end - start), whose slope and curvature are 0 at both ends.
    step         at=0, value=1. 0 before `at`, value from `at` on.
    sine         amplitude=1, frequency (cycles per time unit), start=0, mean=0.
                 mean + amplitude * sin(2 pi frequency (t - start)) from start on, mean before;
                 no end.
    half_sine    start=0, duration, value=1. value * sin(pi (t - start) / duration) on
                 [start, start + duration), 0 elsewhere.
    rectangular  start=0, duration, value=1. value on [start, start + duration), 0 elsewhere.
    triangular   start=0, duration, value=1, peak_at=0.5 (a fraction of the duration, in the open
                 interval (0, 1)). 0 at start, value at start + peak_at * duration, 0 at
                 start + duration, linear between; 0 outside.

AT A JUMP (a step; a rectangular pulse at both edges) the factor at the jump time is the value
AFTER the jump: a step is on for t >= at, a pulse for start <= t < start + duration. A corner is
computed once (start + duration as a float) and that same number is the output time and the side
test.

CORNERS AND PEAKS of a curve: a table, every point; a ramp, start and end; a step, `at`; a sine,
start and its peaks and troughs start + (2k + 1) / (4 frequency); a half_sine and a rectangular
pulse, start, start + duration / 2 and start + duration (the mid point of a rectangular pulse
counts as its peak); a triangular pulse, start, start + peak_at * duration and start + duration.

OUTPUT TIMES of a history (duration D, count n, its curves): the candidates are D * k / n for
k = 1 .. n - 1, D itself for k = n, and every corner and peak c of every curve with 0 < c <= D.
Sorted, a candidate within MERGE_REL_TOL * D of the one before it joins its group, and 0 starts
the first group. A group is ONE time: dropped when it holds 0 (0 is never an output time), else D
when it holds D, else its largest corner or peak, else its even time. The result increases
strictly and ends with D. A group that holds two corners or peaks of ONE curve is refused
(corners_merge, naming the curve and the two times): a curve's own corners lie more than the
tolerance apart, so only a chain through the candidates between them (corners and peaks of other
curves, even times) can join them, and one output time would lose the curve's change between
them. For this a curve's corner AT 0 is a member of the group of 0.

SAMPLED TABLE of one curve of a history: sample(curve, [0.0] + output_times(...)), that is (0, f(0))
and then (t, f(t)) at EVERY output time of the history. It never repeats a time, so a jump at a
corner c becomes a linear change over the interval that ends at c.

CAPS, PROVISIONAL (no measured basis yet): 2 to MAX_TABLE_POINTS points per table, at most
MAX_OUTPUT_TIMES output times after the merge, and at most MAX_CANDIDATE_TIMES candidates (n plus
the corners and peaks of the curves inside D, counted by arithmetic) before any candidate list is
made. A CSV file is read line by line and refused at its data line MAX_TABLE_POINTS + 1.

REFUSALS: LoadCurveError (a PipelineError) with `branch`, one of BRANCHES, and a message that is
one sentence and stands alone; nothing is returned. Every number must be an int or a float that is
not a bool, and finite.
"""

from __future__ import annotations

import bisect
import math
import os
import re

from core.logging_setup import PipelineError

# PROVISIONAL: 2 to 10,000 points per table (10,000 = 1 s at 10 kHz, unmeasured).
MIN_TABLE_POINTS = 2
MAX_TABLE_POINTS = 10_000
# PROVISIONAL: at most 200 output times, counted after the merge (time and disk per output time
# unmeasured; the solved dynamics leaves set it).
MAX_OUTPUT_TIMES = 200
# PROVISIONAL: the work cap on the candidates of a history, checked by arithmetic before any list
# of candidates is made.
MAX_CANDIDATE_TIMES = 2_000
# PROVISIONAL: candidates closer than MERGE_REL_TOL x the duration are one output time.
MERGE_REL_TOL = 1e-9
# PROVISIONAL: a CSV line longer than this is refused before it is read whole (a line of two
# numbers is far shorter).
_MAX_CSV_LINE_CHARS = 1_000

SHAPES = ("table", "ramp", "step", "sine", "half_sine", "rectangular", "triangular")

BRANCHES = (
    "not_increasing", "negative_time", "not_finite", "too_few", "too_many", "csv_unreadable",
    "csv_columns", "unknown_shape", "unknown_parameter", "too_many_output_times",
    "missing_parameter", "out_of_range", "corners_merge", "wrong_type",
)

_PARAMETERS = {
    "table": ("points", "csv"),
    "ramp": ("start", "end", "value", "smooth"),
    "step": ("at", "value"),
    "sine": ("amplitude", "frequency", "start", "mean"),
    "half_sine": ("start", "duration", "value"),
    "rectangular": ("start", "duration", "value"),
    "triangular": ("start", "duration", "value", "peak_at"),
}

# A CSV cell is a number when it is a decimal number, or one of the words of a number that is not
# finite (refused as not finite, never read as text).
_NUMBER_TEXT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_NOT_FINITE_WORDS = frozenset({"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})

_EVEN, _CORNER = 1, 2


class LoadCurveError(PipelineError):
    """A load curve, a CSV file of points or a request for output times that is refused.

    `branch` is the short id of the refusal, one of BRANCHES; the message is one sentence that
    stands alone and names the value, the line or the point.
    """

    def __init__(self, branch: str, message: str):
        super().__init__(message)
        self.branch = branch


# ---------------------------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------------------------

_SHOWN_CHARS = 60


def _shown(value) -> str:
    """The value as a short text for a message, at most _SHOWN_CHARS characters. A text, a list,
    a tuple or an object is cut BEFORE it is written out, so a large input is never copied whole."""
    text = _written_upto(value, _SHOWN_CHARS + 1)
    return text if len(text) <= _SHOWN_CHARS else text[:_SHOWN_CHARS - 3] + "..."


def _written_upto(value, room: int) -> str:
    """repr(value) when it is shorter than `room` characters; else a text of at least `room`
    characters whose first `room` are those of repr(value) (a cut text may show other quote marks;
    a list or dict that holds itself is written out again, not as `[...]`). A str, bytes, list,
    tuple or dict (exactly these types) is read only as far as that needs."""
    room = max(room, 0)
    kind = type(value)
    if kind is str or kind is bytes:
        return repr(value[:room])
    if kind is list or kind is tuple or kind is dict:
        opening, closing = {list: "[]", tuple: "()", dict: "{}"}[kind]
        text = opening
        for index, item in enumerate(value.items() if kind is dict else value):
            if len(text) >= room:
                return text
            if index:
                text += ", "
            if kind is dict:
                text += _written_upto(item[0], room - len(text)) + ": "
                text += _written_upto(item[1], room - len(text))
            else:
                text += _written_upto(item, room - len(text))
        if kind is tuple and len(value) == 1:
            text += ","
        return text + closing
    try:
        return repr(value)
    except ValueError:  # an int longer than Python's limit for printing
        return f"a {kind.__name__} too long to show"


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _as_float(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LoadCurveError(
            "wrong_type",
            f"{_upper_first(what)} must be a number, but it is {_shown(value)} ({type(value).__name__}).")
    try:
        return float(value)
    except OverflowError:
        return math.inf


def _number(value, what: str) -> float:
    number = _as_float(value, what)
    if not math.isfinite(number):
        raise LoadCurveError("not_finite", f"{_upper_first(what)} must be a finite number, but it is {_shown(value)}.")
    return number


def _time(value, what: str) -> float:
    number = _number(value, what)
    if number < 0:
        raise LoadCurveError(
            "negative_time",
            f"{_upper_first(what)} is {number!r}, but a load-curve time cannot be negative (times start at 0).")
    return number + 0.0  # -0.0 becomes 0.0


def _above_zero(value, what: str) -> float:
    number = _number(value, what)
    if number <= 0:
        raise LoadCurveError("out_of_range", f"{_upper_first(what)} must be above 0, but it is {number!r}.")
    return number


def _history_duration(value) -> float:
    number = _as_float(value, "the duration of the history")
    if not (math.isfinite(number) and number > 0):
        raise LoadCurveError(
            "out_of_range", f"The duration of the history must be a finite number above 0, but it is {_shown(value)}.")
    return number


def _output_count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LoadCurveError(
            "wrong_type",
            f"The number of output times must be a whole number, but it is {_shown(value)} ({type(value).__name__}).")
    if isinstance(value, float) or value < 1:
        raise LoadCurveError(
            "out_of_range", f"The number of output times must be a whole number of at least 1, but it is {_shown(value)}.")
    if value > MAX_OUTPUT_TIMES:
        raise LoadCurveError(
            "too_many_output_times",
            f"The history asks for {_shown(value)} output times; at most {MAX_OUTPUT_TIMES} are allowed.")
    return value


# ---------------------------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------------------------

class Curve:
    """One load curve; build it with curve_from_spec.

    `shape` is its shape name and `parameters` its parameters as read, defaults filled in (a
    table: `points`, a list of (time, factor), and `csv`, the path given, when read from a file).
    """

    shape = ""
    _corners: tuple = ()

    def __init__(self, parameters: dict):
        self.parameters = parameters

    def __repr__(self) -> str:
        return f"<load curve {self.shape}>"

    def factor(self, t) -> float:
        """The factor at time t (a number >= 0)."""
        time = _time(t, "the time at which a load-curve factor is asked")
        value = self._value(time)
        if not math.isfinite(value):
            raise LoadCurveError(
                "out_of_range",
                f"The factor of the {self.shape} load curve at time {time!r} is {value!r}, not a finite number: "
                f"its parameters are too large to evaluate.")
        return value

    def corners_and_peaks(self, duration) -> list:
        """The corners and peaks c of the curve with 0 < c <= duration, sorted.

        Refused before any list is made when they number more than MAX_CANDIDATE_TIMES (counted by
        arithmetic), and refused (corners_merge) when two corners or peaks in [0, duration] lie
        within MERGE_REL_TOL x duration of each other: the merge would make them one output time.
        """
        return [time for time in self._checked_corners(_history_duration(duration)) if time > 0]

    def _checked_corners(self, d: float) -> list:
        """The corners and peaks c <= d, sorted (0 included when it is one), refused as
        corners_and_peaks says."""
        count = self._count_in(d)
        if count > MAX_CANDIDATE_TIMES:
            raise LoadCurveError(
                "too_many_output_times",
                f"The {self.shape} load curve has at least {count} corners and peaks inside the duration {d!r}; "
                f"at most {MAX_CANDIDATE_TIMES} candidate output times are examined.")
        times = self._corners_upto(d)
        tolerance = MERGE_REL_TOL * d
        for earlier, later in zip(times, times[1:]):
            if later - earlier <= tolerance:
                raise LoadCurveError(
                    "corners_merge",
                    f"Two corners of the {self.shape} load curve, at times {earlier!r} and {later!r}, lie within "
                    f"{tolerance!r} of each other ({MERGE_REL_TOL!r} of the duration {d!r}), so they would merge into "
                    f"one output time and the change of the curve between them would be lost.")
        return times

    # A shape with a fixed set of corners lists them, sorted, in _corners.
    def _count_in(self, d: float) -> int:
        """The number of corners and peaks c with 0 < c <= d, by arithmetic (a value above
        MAX_CANDIDATE_TIMES may stand for any larger number)."""
        return sum(1 for time in self._corners if 0 < time <= d)

    def _corners_upto(self, d: float) -> list:
        """The corners and peaks c with c <= d, sorted (0 included when it is one)."""
        return sorted(time for time in self._corners if time <= d)

    def _value(self, t: float) -> float:
        raise NotImplementedError


class _Table(Curve):
    shape = "table"

    def __init__(self, points: list, csv=None):
        parameters = {"points": points}
        if csv is not None:
            parameters["csv"] = csv
        super().__init__(parameters)
        self._times = [time for time, _ in points]
        self._factors = [factor for _, factor in points]

    def _value(self, t: float) -> float:
        times, factors = self._times, self._factors
        if t <= times[0]:
            return factors[0]
        if t >= times[-1]:
            return factors[-1]
        i = bisect.bisect_right(times, t)  # times[i - 1] <= t < times[i]
        t0, t1, f0, f1 = times[i - 1], times[i], factors[i - 1], factors[i]
        return f0 + (t - t0) * (f1 - f0) / (t1 - t0)

    def _count_in(self, d: float) -> int:
        return bisect.bisect_right(self._times, d) - bisect.bisect_right(self._times, 0.0)

    def _corners_upto(self, d: float) -> list:
        return self._times[:bisect.bisect_right(self._times, d)]


class _Ramp(Curve):
    shape = "ramp"

    def __init__(self, start: float, end: float, value: float, smooth: bool):
        super().__init__({"start": start, "end": end, "value": value, "smooth": smooth})
        self.start, self.end, self.value, self.smooth = start, end, value, smooth
        self._corners = (start, end)

    def _value(self, t: float) -> float:
        if t <= self.start:
            return 0.0
        if t >= self.end:
            return self.value
        x = (t - self.start) / (self.end - self.start)
        if self.smooth:
            return self.value * x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)
        return self.value * x


class _Step(Curve):
    shape = "step"

    def __init__(self, at: float, value: float):
        super().__init__({"at": at, "value": value})
        self.at, self.value = at, value
        self._corners = (at,)

    def _value(self, t: float) -> float:
        return self.value if t >= self.at else 0.0


class _Sine(Curve):
    shape = "sine"

    def __init__(self, amplitude: float, frequency: float, start: float, mean: float):
        super().__init__({"amplitude": amplitude, "frequency": frequency, "start": start, "mean": mean})
        self.amplitude, self.frequency, self.start, self.mean = amplitude, frequency, start, mean

    def _value(self, t: float) -> float:
        if t < self.start:
            return self.mean
        phase = 2.0 * math.pi * self.frequency * (t - self.start)
        if not math.isfinite(phase):
            raise LoadCurveError(
                "out_of_range",
                f"The phase of the sine load curve at time {t!r} is not a finite number: its frequency "
                f"{self.frequency!r} is too large to evaluate.")
        return self.mean + self.amplitude * math.sin(phase)

    def _peak_count(self, d: float) -> int:
        """The number of peaks and troughs start + (2k + 1) / (4 frequency) <= d, by arithmetic;
        MAX_CANDIDATE_TIMES + 1 stands for any number above the cap."""
        quarters = (d - self.start) * 4.0 * self.frequency
        if not math.isfinite(quarters) or quarters > 4.0 * (MAX_CANDIDATE_TIMES + 2):
            return MAX_CANDIDATE_TIMES + 1
        if quarters < 1.0:
            return 0
        return int((quarters - 1.0) // 2.0) + 1

    def _count_in(self, d: float) -> int:
        kink = 1 if 0 < self.start <= d else 0
        return min(kink + self._peak_count(d), MAX_CANDIDATE_TIMES + 1)

    def _corners_upto(self, d: float) -> list:
        times = [self.start] if self.start <= d else []
        quarter = 4.0 * self.frequency
        # One more k than counted, so a count rounded down still reaches every peak <= d.
        for k in range(self._peak_count(d) + 1):
            peak = self.start + (2 * k + 1) / quarter
            if peak > d:
                break
            times.append(peak)
        return times


class _Pulse(Curve):
    """half_sine, rectangular and triangular: corners start, mid (the peak) and end."""

    def __init__(self, shape: str, start: float, duration: float, value: float, peak_at=None):
        parameters = {"start": start, "duration": duration, "value": value}
        if peak_at is not None:
            parameters["peak_at"] = peak_at
        super().__init__(parameters)
        self.shape = shape
        end = start + duration
        if not math.isfinite(end):
            raise LoadCurveError(
                "out_of_range",
                f"The end of the {shape} load curve, start {start!r} plus duration {duration!r}, is not a finite number.")
        mid = start + (peak_at * duration if peak_at is not None else duration / 2)
        if not start < mid < end:
            raise LoadCurveError(
                "corners_merge",
                f"The start, peak and end of the {shape} load curve ({start!r}, {mid!r}, {end!r}) are not distinct "
                f"numbers: its duration {duration!r} is too short beside its start, so the pulse would vanish.")
        self.start, self.duration, self.value, self.mid, self.end = start, duration, value, mid, end
        self._corners = (start, mid, end)

    def _value(self, t: float) -> float:
        if t < self.start or t >= self.end:
            return 0.0
        if self.shape == "rectangular":
            return self.value
        if self.shape == "half_sine":
            return self.value * math.sin(math.pi * (t - self.start) / self.duration)
        if t <= self.mid:
            return self.value * (t - self.start) / (self.mid - self.start)
        return self.value * (self.end - t) / (self.end - self.mid)


# ---------------------------------------------------------------------------------------------
# Building a curve from a spec
# ---------------------------------------------------------------------------------------------

def _required(shape: str, given: dict, name: str):
    if name not in given:
        raise LoadCurveError("missing_parameter", f"The {shape} load curve needs the parameter '{name}', which has no default.")
    return given[name]


def _typed_points(raw) -> list:
    if not isinstance(raw, (list, tuple)):
        raise LoadCurveError(
            "wrong_type",
            f"The points of a table load curve must be a list of [time, factor] pairs, but they are "
            f"{_shown(raw)} ({type(raw).__name__}).")
    count = len(raw)
    if count < MIN_TABLE_POINTS:
        raise LoadCurveError(
            "too_few",
            f"The load-curve table has {count} point{'' if count == 1 else 's'}; it needs at least {MIN_TABLE_POINTS} "
            f"(a load that stays constant needs no curve).")
    if count > MAX_TABLE_POINTS:
        raise LoadCurveError(
            "too_many", f"The load-curve table has {count} points; it takes at most {MAX_TABLE_POINTS}.")
    points = []
    for number, pair in enumerate(raw, 1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise LoadCurveError(
                "wrong_type", f"Point {number} of the load-curve table must be a pair [time, factor], but it is {_shown(pair)}.")
        time = _time(pair[0], f"the time of point {number} of the load-curve table")
        factor = _number(pair[1], f"the factor of point {number} of the load-curve table")
        if points and time <= points[-1][0]:
            raise LoadCurveError(
                "not_increasing",
                f"The times of the load-curve table must increase strictly, but point {number} (time {time!r}) "
                f"does not come after point {number - 1} (time {points[-1][0]!r}).")
        points.append((time, factor))
    return points


def _table(given: dict) -> Curve:
    if "points" in given and "csv" in given:
        raise LoadCurveError(
            "unknown_parameter", "A table load curve takes its points from 'points' or from 'csv', never from both.")
    if "csv" in given:
        path = given["csv"]
        return _Table(read_csv_points(path), os.fspath(path))
    if "points" not in given:
        raise LoadCurveError(
            "missing_parameter",
            "The table load curve needs the parameter 'points' (a list of [time, factor] pairs) or 'csv' "
            "(the path of a CSV file); neither has a default.")
    return _Table(_typed_points(given["points"]))


def _ramp(given: dict) -> Curve:
    end_given = _required("ramp", given, "end")
    start = _time(given.get("start", 0), "the parameter 'start' of the ramp load curve")
    end = _time(end_given, "the parameter 'end' of the ramp load curve")
    value = _number(given.get("value", 1), "the parameter 'value' of the ramp load curve")
    smooth = given.get("smooth", False)
    if not isinstance(smooth, bool):
        raise LoadCurveError(
            "wrong_type",
            f"The parameter 'smooth' of the ramp load curve must be true or false, but it is {_shown(smooth)} "
            f"({type(smooth).__name__}).")
    if end <= start:
        raise LoadCurveError(
            "out_of_range", f"The end of the ramp load curve ({end!r}) must come after its start ({start!r}).")
    return _Ramp(start, end, value, smooth)


def _step(given: dict) -> Curve:
    at = _time(given.get("at", 0), "the parameter 'at' of the step load curve")
    value = _number(given.get("value", 1), "the parameter 'value' of the step load curve")
    return _Step(at, value)


def _sine(given: dict) -> Curve:
    frequency_given = _required("sine", given, "frequency")
    amplitude = _number(given.get("amplitude", 1), "the parameter 'amplitude' of the sine load curve")
    frequency = _above_zero(frequency_given, "the parameter 'frequency' of the sine load curve (cycles per time unit)")
    start = _time(given.get("start", 0), "the parameter 'start' of the sine load curve")
    mean = _number(given.get("mean", 0), "the parameter 'mean' of the sine load curve")
    return _Sine(amplitude, frequency, start, mean)


def _pulse(shape: str):
    def build(given: dict) -> Curve:
        duration_given = _required(shape, given, "duration")
        start = _time(given.get("start", 0), f"the parameter 'start' of the {shape} load curve")
        duration = _above_zero(duration_given, f"the parameter 'duration' of the {shape} load curve")
        value = _number(given.get("value", 1), f"the parameter 'value' of the {shape} load curve")
        peak_at = None
        if shape == "triangular":
            peak_at = _number(given.get("peak_at", 0.5), "the parameter 'peak_at' of the triangular load curve")
            if not 0 < peak_at < 1:
                raise LoadCurveError(
                    "out_of_range",
                    f"The parameter 'peak_at' of the triangular load curve must lie in the open interval (0, 1), a "
                    f"fraction of the duration, but it is {peak_at!r}; a pulse whose peak is at its start or end is "
                    f"typed as a table.")
        return _Pulse(shape, start, duration, value, peak_at)
    return build


_BUILDERS = {
    "table": _table,
    "ramp": _ramp,
    "step": _step,
    "sine": _sine,
    "half_sine": _pulse("half_sine"),
    "rectangular": _pulse("rectangular"),
    "triangular": _pulse("triangular"),
}


def curve_from_spec(spec) -> Curve:
    """The Curve of a spec: {"shape": <one of SHAPES>, <the shape's parameters>} (module docstring)."""
    if not isinstance(spec, dict):
        raise LoadCurveError(
            "wrong_type",
            f"A load-curve spec must be an object with the key 'shape', but it is {_shown(spec)} ({type(spec).__name__}).")
    if "shape" not in spec:
        raise LoadCurveError("missing_parameter", f"A load-curve spec needs the key 'shape', one of: {', '.join(SHAPES)}.")
    shape = spec["shape"]
    if not isinstance(shape, str):
        raise LoadCurveError(
            "wrong_type",
            f"The shape of a load curve must be a text, one of: {', '.join(SHAPES)}; but it is {_shown(shape)} "
            f"({type(shape).__name__}).")
    if shape not in _PARAMETERS:
        raise LoadCurveError(
            "unknown_shape", f"The load-curve shape {_shown(shape)} is not known; the shapes are: {', '.join(SHAPES)}.")
    given = {key: value for key, value in spec.items() if key != "shape"}
    names = _PARAMETERS[shape]
    unknown = [key for key in given if key not in names]
    if unknown:
        raise LoadCurveError(
            "unknown_parameter",
            f"The {shape} load curve has no parameter {', '.join(_shown(key) for key in unknown)}; "
            f"it takes: {', '.join(names)}.")
    return _BUILDERS[shape](given)


# ---------------------------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------------------------

def _cell_number(text: str):
    """The number a CSV cell reads as, or None when it reads as no number."""
    if _NUMBER_TEXT.fullmatch(text) or text.lower() in _NOT_FINITE_WORDS:
        return float(text)
    return None


# WINDOWS-UNTESTED [W-086]: the load-curve CSV is opened as UTF-8 text (a byte-order mark is skipped) with universal newlines, so CRLF lines read as LF lines, and a relative path is taken from the working directory; a file in a legacy code page is refused as not UTF-8, and a decimal comma is refused as a wrong column count | RISK: LOW | VERIFY: on Windows read a CSV saved by Excel and one saved by Notepad (CRLF, with and without a byte-order mark) and one given by a path with backslashes; each must give the same points as on macOS
def read_csv_points(path) -> list:
    """The (time, factor) points of a CSV file: two cells per line, `time,factor`.

    Blank lines are skipped. The first line that is not blank is a header only when NEITHER of its
    cells reads as a number; a line with one number and one other cell is refused (csv_unreadable,
    naming the line), never dropped. The file is read line by line and refused at its data line
    MAX_TABLE_POINTS + 1. Times must be >= 0 and increase strictly; every number must be finite.
    """
    if isinstance(path, bool) or not isinstance(path, (str, os.PathLike)):
        raise LoadCurveError(
            "wrong_type",
            f"The csv of a table load curve must be the path of a CSV file (a text), but it is {_shown(path)} "
            f"({type(path).__name__}).")
    shown = repr(os.fspath(path))
    points = []
    previous_line = 0
    first = True
    number = 0
    try:
        with open(path, encoding="utf-8-sig", newline=None) as handle:
            while True:
                line = handle.readline(_MAX_CSV_LINE_CHARS + 1)
                if line == "":
                    break
                number += 1
                if len(line) > _MAX_CSV_LINE_CHARS and not line.endswith("\n"):
                    raise LoadCurveError(
                        "csv_unreadable",
                        f"The load-curve file {shown} cannot be read: line {number} is longer than "
                        f"{_MAX_CSV_LINE_CHARS} characters.")
                text = line.strip()
                if not text:
                    continue
                cells = [cell.strip() for cell in text.split(",")]
                if len(cells) != 2:
                    raise LoadCurveError(
                        "csv_columns",
                        f"The load-curve file {shown} has {len(cells)} column{'' if len(cells) == 1 else 's'} on line "
                        f"{number}; each line must hold exactly 2 cells, time and factor, separated by a comma.")
                values = [_cell_number(cell) for cell in cells]
                header_line = first
                first = False
                if header_line and values[0] is None and values[1] is None:
                    continue  # the header
                for cell, value in zip(cells, values):
                    if value is None:
                        note = " (a header line holds no number at all)" if header_line else ""
                        raise LoadCurveError(
                            "csv_unreadable",
                            f"The load-curve file {shown} cannot be read: on line {number} the cell {cell!r} is not a "
                            f"number{note}.")
                if len(points) >= MAX_TABLE_POINTS:
                    raise LoadCurveError(
                        "too_many",
                        f"The load-curve file {shown} holds more than {MAX_TABLE_POINTS} data lines (line {number} is "
                        f"data line {MAX_TABLE_POINTS + 1}); a load-curve table takes at most {MAX_TABLE_POINTS} points.")
                time = _time(values[0], f"the time on line {number} of the load-curve file {shown}")
                factor = _number(values[1], f"the factor on line {number} of the load-curve file {shown}")
                if points and time <= points[-1][0]:
                    raise LoadCurveError(
                        "not_increasing",
                        f"The times of the load-curve file {shown} must increase strictly, but line {number} "
                        f"(time {time!r}) does not come after line {previous_line} (time {points[-1][0]!r}).")
                previous_line = number
                points.append((time, factor))
    except UnicodeDecodeError:
        raise LoadCurveError("csv_unreadable", f"The load-curve file {shown} cannot be read: it is not UTF-8 text.") from None
    except OSError as error:
        reason = error.strerror or type(error).__name__
        raise LoadCurveError("csv_unreadable", f"The load-curve file {shown} cannot be read: {reason}.") from None
    if len(points) < MIN_TABLE_POINTS:
        raise LoadCurveError(
            "too_few",
            f"The load-curve file {shown} holds {len(points)} data line{'' if len(points) == 1 else 's'}; a load-curve "
            f"table needs at least {MIN_TABLE_POINTS} points (a load that stays constant needs no curve).")
    return points


# ---------------------------------------------------------------------------------------------
# Output times and sampling
# ---------------------------------------------------------------------------------------------

def _kept(group: list, curves, duration: float, tolerance: float):
    """The one time a merge group of (time, kind, curve number) stands for, or None when the group
    holds 0; refused (corners_merge) when it holds two corners or peaks of one curve."""
    first = {}
    for time, kind, number in group:
        if kind != _CORNER:
            continue
        if number in first:
            raise LoadCurveError(
                "corners_merge",
                f"Curve {number} of the history, the {curves[number - 1].shape} load curve, has corners or peaks at "
                f"times {first[number]!r} and {time!r} that the merge joins into one output time through the times "
                f"between them (corners or peaks of other curves, or even output times, each within {tolerance!r} of "
                f"the one before: {MERGE_REL_TOL!r} of the duration {duration!r}), so the change of the curve between "
                f"them would be lost.")
        first[number] = time
    if any(kind == 0 for _, kind, _ in group):
        return None
    if any(time == duration for time, _, _ in group):
        return duration
    corners = [time for time, kind, _ in group if kind == _CORNER]
    if corners:
        return max(corners)
    return max(time for time, _, _ in group)


def output_times(duration, count, curves) -> list:
    """The output times of a history of `duration` with `count` even times and the corners and
    peaks of `curves` (a list of Curve); the rule stands in the module docstring.

    Refused (too_many_output_times) at once when `count` is above MAX_OUTPUT_TIMES, before any list
    when `count` plus the corners and peaks inside the duration (counted by arithmetic) is above
    MAX_CANDIDATE_TIMES, and after the merge when more than MAX_OUTPUT_TIMES times are left;
    refused (corners_merge) when one merge group holds two corners or peaks of one curve.
    """
    d = _history_duration(duration)
    n = _output_count(count)
    if not isinstance(curves, (list, tuple)):
        raise LoadCurveError(
            "wrong_type",
            f"The curves of a history must be a list of load curves, but they are {_shown(curves)} ({type(curves).__name__}).")
    for number, curve in enumerate(curves, 1):
        if not isinstance(curve, Curve):
            raise LoadCurveError(
                "wrong_type",
                f"Curve {number} of the history must be a load curve made by curve_from_spec, but it is {_shown(curve)} "
                f"({type(curve).__name__}).")
    if not math.isfinite(d * n):
        raise LoadCurveError("out_of_range", f"The duration of the history ({d!r}) is too large to divide into {n} output times.")
    extra = sum(curve._count_in(d) for curve in curves)
    if n + extra > MAX_CANDIDATE_TIMES:
        raise LoadCurveError(
            "too_many_output_times",
            f"The history asks for {n} output times and its curves have at least {extra} corners and peaks inside the "
            f"duration {d!r}: more than the {MAX_CANDIDATE_TIMES} candidate times the merge examines, where at most "
            f"{MAX_OUTPUT_TIMES} output times are allowed.")
    # A candidate is (time, kind, curve number); the curve number of an even time is 0.
    candidates = [(d * k / n, _EVEN, 0) for k in range(1, n)]
    candidates.append((d, _EVEN, 0))  # the last output time is D itself, not D * n / n
    for number, curve in enumerate(curves, 1):
        # A corner AT 0 is a candidate too: it joins the group of 0 (dropped as before), so a chain
        # from 0 to a later corner of the same curve is seen.
        candidates.extend((time, _CORNER, number) for time in curve._checked_corners(d))
    candidates.sort()
    tolerance = MERGE_REL_TOL * d
    kept = []
    group = [(0.0, 0, 0)]
    for item in candidates:
        if item[0] - group[-1][0] <= tolerance:
            group.append(item)
        else:
            kept.append(_kept(group, curves, d, tolerance))
            group = [item]
    kept.append(_kept(group, curves, d, tolerance))
    times = [time for time in kept if time is not None]
    if len(times) > MAX_OUTPUT_TIMES:
        raise LoadCurveError(
            "too_many_output_times",
            f"The history has {len(times)} output times after its {n} asked times and the corners and peaks of its "
            f"curves are merged; at most {MAX_OUTPUT_TIMES} are allowed.")
    return times


def sample(curve, times) -> list:
    """[(t, curve.factor(t)), ...] at the given times, which must be numbers >= 0 that increase
    strictly. The table of one curve of a history is sample(curve, [0.0] + output_times(...))."""
    if not isinstance(curve, Curve):
        raise LoadCurveError(
            "wrong_type", f"Only a load curve made by curve_from_spec can be sampled, not {_shown(curve)} ({type(curve).__name__}).")
    if not isinstance(times, (list, tuple)):
        raise LoadCurveError(
            "wrong_type", f"The sampling times must be a list of numbers, but they are {_shown(times)} ({type(times).__name__}).")
    if not times:
        raise LoadCurveError("too_few", "Sampling a load curve needs at least one time, and the list of sampling times is empty.")
    table = []
    for number, value in enumerate(times, 1):
        time = _time(value, f"sampling time {number}")
        if table and time <= table[-1][0]:
            raise LoadCurveError(
                "not_increasing",
                f"The sampling times must increase strictly, but time {number} ({time!r}) does not come after "
                f"time {number - 1} ({table[-1][0]!r}).")
        table.append((time, curve.factor(time)))
    return table
