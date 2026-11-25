"""Array math and game-level rules for screenshot predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.config import AgeGroup
from app.core.labels import AGE_GROUPS

FloatArray = NDArray[np.floating]
Probability = Annotated[float, Field(ge=0, le=1)]


@dataclass(frozen=True)
class Head:
    scaler_mean: FloatArray
    scaler_scale: FloatArray
    coef: FloatArray
    intercept: FloatArray

    def probabilities(self, embeddings: FloatArray) -> FloatArray:
        z = (embeddings - self.scaler_mean) / self.scaler_scale
        return softmax(z @ self.coef.T + self.intercept)


def softmax(logits: FloatArray) -> FloatArray:
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


class _RuleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _MeanParams(_RuleModel):
    pass


class _ThresholdParams(_RuleModel):
    t_d: Probability
    t_r: Probability


class _CountParams(_ThresholdParams):
    k: int = Field(ge=1)


class _Rule(_RuleModel):
    cv: dict[str, Any] = Field(default_factory=dict)


class MeanRule(_Rule):
    family: Literal["mean"] = "mean"
    params: _MeanParams


class CountRule(_Rule):
    family: Literal["count"]
    params: _CountParams


class MeanThresholdRule(_Rule):
    family: Literal["mean_threshold"]
    params: _ThresholdParams


Rule = Annotated[MeanRule | CountRule | MeanThresholdRule, Field(discriminator="family")]
RULE_SCHEMA: TypeAdapter[Rule] = TypeAdapter(Rule)
DEFAULT_RULE = MeanRule(params=_MeanParams())


def game_group(probabilities: FloatArray, rule: Rule) -> AgeGroup:
    if isinstance(rule, MeanRule):
        return AGE_GROUPS[int(probabilities.mean(axis=0).argmax())]
    dewasa = probabilities[:, 2]
    remaja_or_dewasa = probabilities[:, 1] + dewasa
    if isinstance(rule, CountRule):
        k = min(rule.params.k, len(probabilities))
        if np.count_nonzero(dewasa >= rule.params.t_d) >= k:
            return "dewasa"
        if np.count_nonzero(remaja_or_dewasa >= rule.params.t_r) >= k:
            return "remaja"
    else:
        if dewasa.mean() >= rule.params.t_d:
            return "dewasa"
        if remaja_or_dewasa.mean() >= rule.params.t_r:
            return "remaja"
    return "anak"
