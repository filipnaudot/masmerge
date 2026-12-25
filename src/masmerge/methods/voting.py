from masmerge.schemas import WorkerResponse


def _vote(responses: list[WorkerResponse], options: dict[str, str], use_confidence: bool) -> str:
    if not responses or not options:
        raise ValueError("Voting requires recommendations and answer options")
    if len({response.agent_id for response in responses}) != len(responses):
        raise ValueError("Each agent may contribute only one recommendation")
    totals = dict.fromkeys(options, 0)
    for response in responses:
        label = response.recommendation.recommendation_label
        if label not in totals:
            raise ValueError(f"Unknown recommendation label {label}")
        totals[label] += response.recommendation.confidence if use_confidence else 1
    return max(totals, key=totals.__getitem__)


def majority_vote(responses: list[WorkerResponse], options: dict[str, str]) -> str:
    """Select the most frequent label, breaking ties in answer-option order."""
    return _vote(responses, options, use_confidence=False)


def confidence_weighted_vote(responses: list[WorkerResponse], options: dict[str, str]) -> str:
    """Sum raw confidence scores by label, breaking ties in answer-option order."""
    return _vote(responses, options, use_confidence=True)
