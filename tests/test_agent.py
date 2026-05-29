import pytest
from pydantic import ValidationError

from formallymad.agent import Recommendation
from formallymad.utils import normalize_recommendation_label


def test_recommendation_accepts_confidence_in_valid_range() -> None:
    recommendation = Recommendation(recommendation_label="A",
                                    recommendation_text="Alpha",
                                    motivation="Because the source supports it.",
                                    confidence=73)
    assert recommendation.confidence == 73


@pytest.mark.parametrize("confidence", [0, 101])
def test_recommendation_rejects_confidence_outside_valid_range(confidence: int) -> None:
    with pytest.raises(ValidationError):
        Recommendation(recommendation_label="A",
                       recommendation_text="Alpha",
                       motivation="Because the source supports it.",
                       confidence=confidence)


def test_normalize_recommendation_maps_option_letter() -> None:
    assert normalize_recommendation_label("Option B", ["A", "B"]) == "B"
    assert normalize_recommendation_label("B. Beta", ["A", "B"]) == "B"
