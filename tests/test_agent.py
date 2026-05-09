import pytest
from pydantic import ValidationError

from formallymad.agent import Recommendation


def test_recommendation_accepts_confidence_in_valid_range() -> None:
    recommendation = Recommendation(recommendation="A",
                                    motivation="Because the source supports it.",
                                    confidence=73)
    assert recommendation.confidence == 73


@pytest.mark.parametrize("confidence", [0, 101])
def test_recommendation_rejects_confidence_outside_valid_range(confidence: int) -> None:
    with pytest.raises(ValidationError):
        Recommendation(recommendation="A",
                       motivation="Because the source supports it.",
                       confidence=confidence)
