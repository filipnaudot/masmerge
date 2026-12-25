from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from masmerge.datasets import load_contexts, load_tasks
from masmerge.methods.voting import confidence_weighted_vote, majority_vote
from masmerge.orchestration import collect_recommendations, load_worker_definitions
from masmerge.runner import run
from masmerge.schemas import Recommendation, Task, WorkerResponse


def make_response(agent_id: str, label: str, confidence: int) -> WorkerResponse:
    recommendation = Recommendation(recommendation_label=label, recommendation_text=label, motivation="Available evidence", confidence=confidence)
    return WorkerResponse(agent_id, agent_id, "test/model", recommendation, 0.0)


class VotingTests(unittest.TestCase):
    def test_confident_minority_can_defeat_majority(self):
        responses = [make_response("one", "A", 20), make_response("two", "A", 20), make_response("three", "B", 90)]
        self.assertEqual(majority_vote(responses, {"A": "Alpha", "B": "Beta"}), "A")
        self.assertEqual(confidence_weighted_vote(responses, {"A": "Alpha", "B": "Beta"}), "B")

    def test_confidence_uses_sum_of_raw_scores(self):
        responses = [make_response("one", "A", 60), make_response("two", "A", 60), make_response("three", "B", 90)]
        self.assertEqual(confidence_weighted_vote(responses, {"A": "Alpha", "B": "Beta"}), "A")

    def test_both_rules_break_ties_in_option_order(self):
        responses = [make_response("one", "B", 50), make_response("two", "A", 50)]
        for voting_method in [majority_vote, confidence_weighted_vote]:
            self.assertEqual(voting_method(responses, {"A": "Alpha", "B": "Beta"}), "A")
            self.assertEqual(voting_method(list(reversed(responses)), {"B": "Beta", "A": "Alpha"}), "B")

    def test_empty_unknown_and_duplicate_votes_are_rejected(self):
        for responses in [[], [make_response("one", "C", 50)], [make_response("one", "A", 50), make_response("one", "B", 50)]]:
            for voting_method in [majority_vote, confidence_weighted_vote]:
                with self.assertRaises(ValueError):
                    voting_method(responses, {"A": "Alpha", "B": "Beta"})

    def test_confidence_requires_an_integer_in_range(self):
        for confidence in [0, 101, True, 50.5, "50"]:
            with self.assertRaises(ValidationError):
                make_response("one", "A", confidence)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.task = Task("example", "Which approval applies?", {"A": "Alpha", "B": "Beta"}, "B")
        self.contexts = {source: f"private context for {source}" for source in ["company", "customers", "calendar", "slack"]}
        self.calls = []
        self.instances = []
        self.invalid_response = None
        test = self

        class FakeAgent:
            @classmethod
            def from_config(cls, config):
                agent = cls()
                agent.agent_id = config["id"]
                test.instances.append(agent)
                return agent

            def invoke(self, message, *, response_format):
                test.calls.append((self.agent_id, json.loads(message), response_format))
                label = "B" if self.agent_id == "company" else "A"
                recommendation = {
                    "recommendation_label": label,
                    "recommendation_text": test.task.options[label],
                    "motivation": "Reported evidence",
                    "confidence": 90 if label == "B" else 20,
                }
                response = test.invalid_response if test.invalid_response is not None else json.dumps(recommendation)
                return SimpleNamespace(response=response, cost_usd=0.001)

        fake_autom8 = SimpleNamespace(Agent=FakeAgent, load_agent_config=lambda path, agent_id: {"id": agent_id, "model": "test/model"})
        self.autom8_patch = patch.dict("sys.modules", {"autom8": fake_autom8})
        self.autom8_patch.start()
        self.addCleanup(self.autom8_patch.stop)

    def test_each_worker_receives_only_its_context_and_no_ground_truth(self):
        responses = collect_recommendations(self.task, self.contexts)
        self.assertEqual([response.agent_id for response in responses], ["company", "customers", "calendar", "slack"])
        self.assertEqual(len(self.calls), 4)
        for agent_id, payload, response_format in self.calls:
            self.assertEqual(payload, {"question": self.task.question, "options": self.task.options, "source": agent_id, "context": self.contexts[agent_id]})
            self.assertEqual(response_format["json_schema"]["schema"]["properties"]["recommendation_label"]["enum"], ["A", "B"])
            self.assertTrue(response_format["json_schema"]["strict"])
        self.assertTrue(all(response.cost_usd == 0.001 for response in responses))

    def test_each_task_gets_fresh_agent_instances(self):
        collect_recommendations(self.task, self.contexts)
        collect_recommendations(replace(self.task, id="another"), self.contexts)
        self.assertEqual(len({id(agent) for agent in self.instances}), 8)

    def test_invalid_worker_outputs_are_rejected(self):
        invalid_outputs = ["not JSON", '{"recommendation_label": "A"}']
        for updates in [{"recommendation_label": "Z"}, {"recommendation_text": "Wrong answer text"}, {"confidence": 101}, {"extra": "unexpected"}]:
            response = {"recommendation_label": "A", "recommendation_text": "Alpha", "motivation": "Evidence", "confidence": 50} | updates
            invalid_outputs.append(json.dumps(response))
        for invalid_response in invalid_outputs:
            with self.subTest(response=invalid_response):
                self.invalid_response = invalid_response
                with self.assertRaisesRegex(ValueError, "Invalid response from worker"):
                    collect_recommendations(self.task, self.contexts)

    def test_missing_context_fails_before_any_worker_call(self):
        with self.assertRaisesRegex(ValueError, "Missing context"):
            collect_recommendations(self.task, {"company": "One source only"})
        self.assertEqual(self.calls, [])

    def test_runner_saves_shared_responses_and_both_votes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for source, context in self.contexts.items():
                (directory / f"{source}.jsonl").write_text(json.dumps({"id": source, "text": context}), encoding="utf-8")
            question = {"id": self.task.id, "question": self.task.question, "options": self.task.options, "answer_idx": "B"}
            (directory / "questions.jsonl").write_text(json.dumps(question), encoding="utf-8")
            output = directory / "results.jsonl"
            run(directory, output, runs=2)
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(self.calls), 8)
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertEqual(len(record["worker_responses"]), 4)
                self.assertEqual(record["majority_vote"], "A")
                self.assertEqual(record["confidence_weighted_vote"], "B")
                self.assertFalse(record["majority_correct"])
                self.assertTrue(record["confidence_weighted_vote_correct"])
            with self.assertRaises(FileExistsError):
                run(directory, output)
            self.assertEqual(len(self.calls), 8)


class DatasetTests(unittest.TestCase):
    def test_existing_dataset_and_worker_assignments_load(self):
        directory = Path(__file__).resolve().parents[1] / "data" / "multisourceqa"
        definitions = load_worker_definitions()
        sources = [definition["source"] for definition in definitions]
        tasks = load_tasks(directory / "questions.jsonl")
        contexts = load_contexts(directory, sources)
        self.assertEqual(tasks[0].answer_label, "B")
        self.assertIn("company_012", contexts["company"])
        self.assertEqual(set(contexts), set(sources))
