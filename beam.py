"""Piecewise Euler–Bernoulli analysis in N, mm and MPa."""

from bisect import bisect_left
from dataclasses import dataclass
from enum import Enum
from math import fsum, isfinite, pi

import numpy as np
from numpy.polynomial import Polynomial


class Support(str, Enum):
    CANTILEVER = "cantilever"
    SIMPLE = "simple"
    FIXED = "fixed"


class Shape(str, Enum):
    CIRCLE = "circle"
    RECTANGLE = "rectangle"


def positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name}は有限の正数を指定してください。")


@dataclass(frozen=True)
class Section:
    shape: Shape
    width: float
    height: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.shape, Shape):
            raise ValueError("断面形状が無効です。")
        positive(self.width, "直径または幅")
        if self.shape is Shape.RECTANGLE:
            if self.height is None:
                raise ValueError("矩形断面には高さが必要です。")
            positive(self.height, "高さ")

    @property
    def inertia(self) -> float:
        if self.shape is Shape.CIRCLE:
            return pi * self.width**4 / 64
        return self.width * self.height**3 / 12

    @property
    def outer_fiber(self) -> float:
        return (self.width if self.shape is Shape.CIRCLE else self.height) / 2


@dataclass(frozen=True)
class PointLoad:
    x: float
    force: float


@dataclass(frozen=True)
class UniformLoad:
    start: float
    end: float
    intensity: float


@dataclass(frozen=True)
class BeamCase:
    length: float
    support: Support
    section: Section
    material_name: str
    modulus: float
    points: tuple[PointLoad, ...] = ()
    uniforms: tuple[UniformLoad, ...] = ()

    def __post_init__(self) -> None:
        positive(self.length, "梁の長さ")
        positive(self.modulus, "ヤング率")
        if not isinstance(self.support, Support):
            raise ValueError("支持条件が無効です。")
        if not isinstance(self.material_name, str) or not self.material_name.strip():
            raise ValueError("材料名が空です。")
        for index, load in enumerate(self.points, 1):
            if not 0 <= load.x <= self.length or not isfinite(load.force):
                raise ValueError(f"集中荷重 P{index} の位置または荷重値が範囲外です。")
        for index, load in enumerate(self.uniforms, 1):
            if not 0 <= load.start < load.end <= self.length or not isfinite(load.intensity):
                raise ValueError(f"等分布荷重 q{index} は 0 ≤ 開始 < 終了 ≤ 梁長としてください。")


@dataclass(frozen=True)
class Reaction:
    x: float
    force: float
    moment: float | None


class Quantity(Enum):
    SHEAR = 0
    MOMENT = 1
    DEFLECTION = 2


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    curves: tuple[Polynomial, Polynomial, Polynomial]


@dataclass(frozen=True)
class BeamResult:
    case: BeamCase
    reactions: tuple[Reaction, ...]
    segments: tuple[Segment, ...]

    def values_at(self, x: float) -> tuple[float, float, float, float]:
        """Return left shear, right shear, sagging moment and downward deflection."""
        if not 0 <= x <= self.case.length:
            raise ValueError("評価位置は梁の範囲内としてください。")
        index = bisect_left([segment.end for segment in self.segments], x)
        segment = self.segments[index]
        u = (x - segment.start) / (segment.end - segment.start)
        shear, moment, deflection = (float(curve(u)) for curve in segment.curves)
        if x == 0:
            return 0.0, shear, moment, deflection
        if x == segment.end:
            right = self.segments[index + 1].curves[0](0) if x < self.case.length else 0.0
            return shear, float(right), moment, deflection
        return shear, shear, moment, deflection

    def peak(self, quantity: Quantity) -> tuple[float, float]:
        """Return the signed absolute peak and its position, using the first tie."""
        best_value, best_x = 0.0, 0.0
        for segment in self.segments:
            curve = segment.curves[quantity.value]
            roots = curve.deriv().roots()
            candidates = sorted(float(root.real) for root in roots if root.imag == 0 and 0 < root.real < 1)
            for u in (0.0, *candidates, 1.0):
                value = float(curve(u))
                if abs(value) > abs(best_value):
                    best_value = value
                    best_x = segment.start + u * (segment.end - segment.start)
        return best_value, best_x


def segment_curves(state, interval, scaled_load):
    # State uses t = x/L, M/L, and EI*v/L³. u spans one interval from 0 to 1.
    shear, moment, deflection, slope = state
    h = interval
    return (
        Polynomial([shear, -scaled_load * h]),
        Polynomial([moment, shear * h, -scaled_load * h**2 / 2]),
        Polynomial([
            deflection, slope * h, -moment * h**2 / 2,
            -shear * h**3 / 6, scaled_load * h**4 / 24,
        ]),
    )


def propagate(initial, intervals, keep_curves=False):
    state = initial
    curves = []
    for start, end, h, scaled_load, point_at_end in intervals:
        segment = segment_curves(state, h, scaled_load)
        shear, moment, deflection = segment
        v, m, _, slope = state
        end_slope = slope - h * (m + h * (v / 2 - scaled_load * h / 6))
        state = (shear(1) - point_at_end, moment(1), deflection(1), end_slope)
        if keep_curves:
            curves.append((start, end, segment))
    return state, curves


def solve(case: BeamCase) -> BeamResult:
    length = case.length
    stiffness = case.modulus * case.section.inertia
    positive(stiffness, "曲げ剛性 EI")

    breaks = {0.0, length}
    forces: dict[float, list[float]] = {}
    starts: dict[float, list[tuple[int, float]]] = {}
    ends: dict[float, list[int]] = {}
    for load in case.points:
        breaks.add(load.x)
        forces.setdefault(load.x, []).append(load.force)
    for index, load in enumerate(case.uniforms):
        breaks.update((load.start, load.end))
        starts.setdefault(load.start, []).append((index, load.intensity))
        ends.setdefault(load.end, []).append(index)

    positions = sorted(breaks)
    intervals = []
    active_loads: dict[int, float] = {}
    intensity = 0.0
    for start, end in zip(positions, positions[1:]):
        if start in starts or start in ends:
            for index in ends.get(start, ()):
                del active_loads[index]
            active_loads.update(starts.get(start, ()))
            intensity = fsum(active_loads.values())
        end_point = fsum(forces.get(end, ())) if end < length else 0.0
        normalized_length = (end - start) / length
        positive(normalized_length, "梁長に対する荷重区間の比")
        intervals.append((start, end, normalized_length, intensity * length, end_point))

    left_point = fsum(forces.get(0.0, ()))
    right_point = fsum(forces.get(length, ()))
    (free_shear, free_moment, free_v, free_slope), _ = propagate((0.0, 0.0, 0.0, 0.0), intervals)

    if case.support is Support.CANTILEVER:
        initial_shear = right_point - free_shear
        initial_moment = -free_moment - initial_shear
        initial_slope = 0.0
    elif case.support is Support.SIMPLE:
        initial_shear = -free_moment
        initial_moment = 0.0
        initial_slope = -free_v + initial_shear / 6
    else:
        initial_shear, initial_moment = np.linalg.solve(
            [[-1 / 6, -1 / 2], [-1 / 2, -1]],
            [-free_v, -free_slope],
        )
        initial_slope = 0.0

    (end_shear, end_moment, _, _), curves = propagate(
        (initial_shear, initial_moment, 0.0, initial_slope), intervals, keep_curves=True,
    )
    fixed_left = None if case.support is Support.SIMPLE else float(-initial_moment * length)
    reactions = [Reaction(0.0, float(initial_shear + left_point), fixed_left)]
    if case.support is not Support.CANTILEVER:
        fixed_right = float(end_moment * length) if case.support is Support.FIXED else None
        reactions.append(Reaction(length, float(right_point - end_shear), fixed_right))

    segments = tuple(
        Segment(start, end, (shear, moment * length, deflection * (length**3 / stiffness)))
        for start, end, (shear, moment, deflection) in curves
    )
    if not all(np.isfinite(curve.coef).all() for segment in segments for curve in segment.curves):
        raise ValueError("入力の組み合わせが計算できる数値範囲を超えています。")
    return BeamResult(case, tuple(reactions), segments)
