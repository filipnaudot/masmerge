from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import yaml

from masmerge.schemas import Recommendation, Task, WorkerResponse, recommendation_format


DEFAULT_WORKER_CONFIG = Path(__file__).parent / "agents" / "worker_agents.yaml"


def load_worker_definitions(config_path: Path = DEFAULT_WORKER_CONFIG) -> list[dict]:
    with config_path.open(encoding="utf-8") as config_file:
        definitions = yaml.safe_load(config_file)["agents"]
    identifiers = [definition["id"] for definition in definitions]
    if not definitions or len(set(identifiers)) != len(identifiers):
        raise ValueError("Worker configuration must contain unique agent identifiers")
    return definitions


def collect_recommendations(task: Task, contexts: dict[str, str], config_path: Path = DEFAULT_WORKER_CONFIG, max_workers: int = 4) -> list[WorkerResponse]:
    from autom8 import Agent, load_agent_config

    definitions = load_worker_definitions(config_path)
    if not task.options:
        raise ValueError("At least one answer option is required")
    for definition in definitions:
        if definition["source"] not in contexts:
            raise ValueError(f"Missing context for source {definition['source']}")

    def collect_worker(definition: dict) -> WorkerResponse:
        agent_config = load_agent_config(str(config_path), agent_id=definition["id"])
        agent = Agent.from_config(agent_config)
        message = json.dumps({"question": task.question, "options": task.options, "source": definition["source"], "context": contexts[definition["source"]]}, ensure_ascii=False)
        started = perf_counter()
        result = agent.invoke(message, response_format=recommendation_format(task.options))
        latency_seconds = perf_counter() - started
        try:
            recommendation = Recommendation.model_validate_json(result.response)
            if recommendation.recommendation_label not in task.options:
                raise ValueError("Selected label is not an answer option")
            if recommendation.recommendation_text != task.options[recommendation.recommendation_label]:
                raise ValueError("Answer text does not match the selected option")
        except ValueError as error:
            raise ValueError(f"Invalid response from worker {definition['id']}") from error
        return WorkerResponse(definition["id"], definition["source"], agent_config["model"], recommendation, latency_seconds, result.cost_usd)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(collect_worker, definitions))
