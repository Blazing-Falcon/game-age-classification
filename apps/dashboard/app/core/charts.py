"""Geometry for server-rendered charts."""

from dataclasses import dataclass
from math import ceil, floor, log10


@dataclass(frozen=True)
class Tick:
    value: float
    position: float


@dataclass(frozen=True)
class Span:
    left: float
    width: float


@dataclass(frozen=True)
class Scale:
    minimum: float
    maximum: float
    ticks: tuple[Tick, ...]

    def position(self, value: float, *, inverted: bool = False) -> float:
        position = scale_position(value, self.minimum, self.maximum)
        return 100 - position if inverted else position

    def span(self, a: float, b: float) -> Span:
        start, end = sorted((self.position(a), self.position(b)))
        return Span(start, end - start)


def scale_position(value: float, minimum: float, maximum: float) -> float:
    return 100 * (value - minimum) / (maximum - minimum)


def linear_scale(minimum: float, maximum: float, values: tuple[float, ...]) -> Scale:
    return Scale(
        minimum,
        maximum,
        tuple(Tick(value, scale_position(value, minimum, maximum)) for value in values),
    )


def nice_scale(minimum: float, maximum: float, intervals: int = 5) -> Scale:
    if minimum == maximum:
        minimum -= 0.05
        maximum += 0.05
    step = (maximum - minimum) / intervals
    magnitude = 10 ** floor(log10(step))
    step = next(unit * magnitude for unit in (1, 2, 2.5, 5, 10) if unit * magnitude >= step)
    first, last = floor(round(minimum / step, 12)), ceil(round(maximum / step, 12))
    values = tuple(round(index * step, 12) for index in range(first, last + 1))
    return linear_scale(values[0], values[-1], values)


def zoom_scale(values: list[float], intervals: int = 5) -> Scale:
    minimum, maximum = min(values), max(values)
    margin = (maximum - minimum) * 0.04
    return nice_scale(minimum - margin, maximum + margin, intervals)


def heat_bin(value: float) -> int:
    return min(7, 1 + floor(value * 7))


def label_fits(available: float, label_width: float, padding: float = 4) -> bool:
    return label_width + 2 * padding <= available
