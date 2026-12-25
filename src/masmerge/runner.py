import argparse
from dataclasses import asdict
import json
from pathlib import Path

from masmerge.datasets import load_contexts, load_tasks
from masmerge.methods.voting import confidence_weighted_vote, majority_vote
from masmerge.orchestration import DEFAULT_WORKER_CONFIG, collect_recommendations, load_worker_definitions


def run(dataset_directory: Path, output_path: Path, config_path: Path = DEFAULT_WORKER_CONFIG, limit: int | None = None, runs: int = 1, max_workers: int = 4) -> None:
    if runs < 1 or (limit is not None and limit < 1) or max_workers < 1:
        raise ValueError("Runs, task limit, and concurrent workers must be positive")
    definitions = load_worker_definitions(config_path)
    contexts = load_contexts(dataset_directory, list(dict.fromkeys(definition["source"] for definition in definitions)))
    tasks = load_tasks(dataset_directory / "questions.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as results_file:
        for run_number in range(1, runs + 1):
            for task in tasks[:limit]:
                responses = collect_recommendations(task, contexts, config_path, max_workers)
                majority_label = majority_vote(responses, task.options)
                confidence_label = confidence_weighted_vote(responses, task.options)
                record = {
                    "run": run_number,
                    "task": asdict(task),
                    "worker_responses": [asdict(response) | {"recommendation": response.recommendation.model_dump()} for response in responses],
                    "majority_vote": majority_label,
                    "confidence_weighted_vote": confidence_label,
                    "majority_correct": majority_label == task.answer_label,
                    "confidence_weighted_vote_correct": confidence_label == task.answer_label,
                }
                results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                results_file.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect source-specific recommendations and evaluate voting methods")
    parser.add_argument("--data", type=Path, default=Path("data/multisourceqa"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=Path, default=DEFAULT_WORKER_CONFIG)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=4)
    arguments = parser.parse_args()
    run(arguments.data, arguments.output, arguments.workers, arguments.limit, arguments.runs, arguments.max_workers)


if __name__ == "__main__":
    main()
