"""Pure chart geometry."""

import pytest

from app.core.charts import heat_bin, label_fits, nice_scale, scale_position


@pytest.mark.parametrize(
    ("minimum", "maximum", "ticks"),
    [
        (0.442, 0.871, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
        (-0.025, 0.022, [-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03]),
        (0.4, 0.9, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
    ],
)
def test_nice_scale(minimum: float, maximum: float, ticks: list[float]) -> None:
    scale = nice_scale(minimum, maximum)
    assert [tick.value for tick in scale.ticks] == ticks
    assert scale.minimum <= minimum <= maximum <= scale.maximum
    assert scale.ticks[0].position == 0
    assert scale.ticks[-1].position == 100


def test_nice_scale_with_one_value() -> None:
    scale = nice_scale(0.5, 0.5)
    assert scale.minimum < 0.5 < scale.maximum


def test_scale_positions() -> None:
    assert scale_position(-2, -2, 6) == 0
    assert scale_position(2, -2, 6) == 50
    assert scale_position(6, -2, 6) == 100
    scale = nice_scale(0, 1)
    assert scale.position(0.2, inverted=True) == 80
    span = scale.span(0.8, 0.2)
    assert span.left == 20 and span.width == 60


def test_heat_bins() -> None:
    assert [heat_bin((index + 0.5) / 7) for index in range(7)] == list(range(1, 8))
    assert [heat_bin(value) for value in (0, 0.14, 1 / 7, 0.999, 1)] == [1, 1, 2, 7, 7]


def test_label_fit_includes_both_edges() -> None:
    assert label_fits(24, 16)
    assert not label_fits(23, 16)
    assert label_fits(18, 16, padding=1)
