from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    options: dict[str, str]
    answer_label: str | None = None


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    recommendation_label: str = Field(min_length=1)
    recommendation_text: str = Field(min_length=1)
    motivation: str = Field(min_length=1)
    confidence: int = Field(ge=1, le=100)


@dataclass(frozen=True)
class WorkerResponse:
    agent_id: str
    source: str
    model: str
    recommendation: Recommendation
    latency_seconds: float
    cost_usd: float | None = None


def recommendation_format(options: dict[str, str]) -> dict:
    schema = Recommendation.model_json_schema()
    schema["properties"]["recommendation_label"]["enum"] = list(options)
    return {"type": "json_schema", "json_schema": {"name": "recommendation", "schema": schema, "strict": True}}
