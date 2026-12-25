import json
from pathlib import Path

from masmerge.schemas import Task


def load_tasks(path: Path) -> list[Task]:
    with path.open(encoding="utf-8") as question_file:
        records = [json.loads(line) for line in question_file if line.strip()]
    tasks = []
    for record in records:
        if not record["options"] or record["answer_idx"] not in record["options"]:
            raise ValueError(f"Invalid answer options for task {record['id']}")
        tasks.append(Task(id=record["id"], question=record["question"], options=record["options"], answer_label=record["answer_idx"]))
    return tasks


def load_contexts(directory: Path, sources: list[str]) -> dict[str, str]:
    contexts = {}
    for source in sources:
        with (directory / f"{source}.jsonl").open(encoding="utf-8") as context_file:
            records = [json.loads(line) for line in context_file if line.strip()]
        contexts[source] = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    return contexts
