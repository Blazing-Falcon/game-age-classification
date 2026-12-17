"""Read the faithfulness results of the served models' explanations."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.core.charts import linear_scale, nice_scale
from app.services.research_charts import Curve, CurveEpoch, CurvePanel, CurvePoint, Curves

Method = Literal["gradcam", "lime"]
METHODS: tuple[Method, ...] = ("gradcam", "lime")
Share = Annotated[float, Field(ge=0, le=1)]


class Quartiles(BaseModel):
    median: float
    q1: float
    q3: float
    n: int


class Versus(BaseModel):
    p: Share
    share_larger: Share


class MethodResult(BaseModel):
    versus: dict[Literal["random", "random_pixels"], Versus]
    randomization: Quartiles


class ModelResult(BaseModel):
    key: str
    name: str
    curves: dict[str, list[Share]]
    area: dict[str, float]
    drop: dict[str, float]
    methods: dict[Method, MethodResult]
    agreement: Quartiles


class Explainability(BaseModel):
    screenshots: int = Field(ge=1)
    games: int = Field(ge=1)
    fractions: list[Share]
    test_fraction: Share
    random_masks: int
    models: list[ModelResult] = Field(min_length=1)


@dataclass(frozen=True)
class ExplainabilityPage:
    results: Explainability
    curves: Curves

    @property
    def map_drops(self) -> list[float]:
        return [model.drop[method] for model in self.results.models for method in METHODS]

    @property
    def random_drops(self) -> list[float]:
        return [model.drop["random"] for model in self.results.models]


def load_explainability(path: Path) -> ExplainabilityPage:
    results = Explainability.model_validate_json(path.read_bytes())
    shares = [round(100 * value) for value in results.fractions]
    x = linear_scale(shares[0], shares[-1], tuple(range(0, shares[-1] + 1, 10)))
    every = [value for model in results.models for row in model.curves.values() for value in row]
    y = nice_scale(min(every), max(every), 4)
    panels = []
    for model in results.models:
        for method in METHODS:
            series = {
                "random": model.curves["random"],
                "inverted": model.curves[f"{method}_inverted"],
                "map": model.curves[method],
            }
            if any(len(values) != len(shares) for values in series.values()):
                raise ValueError("Every deletion curve needs one value per share of pixels")
            panels.append(
                CurvePanel(
                    key=f"{model.key}.{method}",
                    curves=tuple(
                        Curve(
                            name,
                            tuple(
                                CurvePoint(
                                    share,
                                    value,
                                    x.position(share),
                                    y.position(value, inverted=True),
                                )
                                for share, value in zip(shares, values, strict=True)
                            ),
                            None,
                        )
                        for name, values in series.items()
                    ),
                    epochs=tuple(
                        CurveEpoch(
                            share, x.position(share), tuple(values[i] for values in series.values())
                        )
                        for i, share in enumerate(shares)
                    ),
                    phase_end=None,
                    label=None,
                    label_left=False,
                )
            )
    return ExplainabilityPage(results, Curves(x, y, tuple(panels), 0, max(every)))
