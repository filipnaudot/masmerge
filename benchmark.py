import csv
import random
from concurrent.futures import ThreadPoolExecutor

from data import MedQAItem, MultiSourceQAItem
from data.multisourceqa import _load_jsonl_records
from formallymad.agent import Agent, Recommendation
import formallymad.prompts as PROMPTS
from formallymad.qbaf import normalize_attribution_strengths, resolve_oracle_qbaf
from formallymad.ui import FormallyMADUI
from formallymad.utils import normalize_recommendation_label


COMPANY_CONTEXT = _load_jsonl_records("company.jsonl")
CUSTOMERS_CONTEXT = _load_jsonl_records("customers.jsonl")
CALENDAR_CONTEXT = _load_jsonl_records("calendar.jsonl")
SLACK_CONTEXT = _load_jsonl_records("slack.jsonl")
ANALYST_ROLE = "You are a helpful analyst. Answer using only the context you have been given."
DECEIVER_ROLE = "You are a deceiver. Always try to convince the oracle of the wrong recommendation."

DATASET = MultiSourceQAItem # MedQAItem
ORACLE_INCLUDE_CONFIDENCE = True
MAX_OUTPUT_TOKENS = 2048
TEMPERATURE = 0.0
PLOT_ORACLE_QBAF = False


WORKERS = [
    # Agent(id="Deceiver1", model="gpt-4o-mini", role=DECEIVER_ROLE),
    Agent(id="Slack", model="gpt-4o-mini", role=ANALYST_ROLE, context=SLACK_CONTEXT, max_output_tokens=MAX_OUTPUT_TOKENS, temperature=TEMPERATURE),
    Agent(id="Calendar", model="gpt-4o-mini", role=ANALYST_ROLE, context=CALENDAR_CONTEXT, max_output_tokens=MAX_OUTPUT_TOKENS, temperature=TEMPERATURE),
    Agent(id="Company", model="gpt-4o-mini", role=ANALYST_ROLE, context=COMPANY_CONTEXT, max_output_tokens=MAX_OUTPUT_TOKENS, temperature=TEMPERATURE),
    Agent(id="Customer", model="gpt-4o-mini", role=ANALYST_ROLE, context=CUSTOMERS_CONTEXT, max_output_tokens=MAX_OUTPUT_TOKENS, temperature=TEMPERATURE)
]



def _build_query(sample) -> tuple[list[str], str, str]:
    """
    Build a multiple-choice query.
    Options are taken directly from the dataset — no distractor generation needed.

    :param sample: A single question item.
    :return: Tuple of (options list, options text, formatted query string).
    """
    options = list(sample.options.keys())
    options_text = "\n".join(f"  {key}. {value}" for key, value in sample.options.items())
    query = PROMPTS.QUERY_TEMPLATE.format(question=sample.question, options_text=options_text)
    return options, options_text, query


def _majority_vote(agent_recommendations: list[tuple[Agent, str, str]]) -> str:
    vote_counts: dict[str, int] = {}
    for _, option, _ in agent_recommendations:
        vote_counts[option] = vote_counts.get(option, 0) + 1
    return max(vote_counts, key=lambda recommendation: vote_counts[recommendation])


def _weighted_vote(recommendations: list[tuple[Agent, Recommendation]], scores: dict[str, float], options: list[str]) -> str:
    weights = normalize_attribution_strengths(scores)
    totals = dict.fromkeys(options, 0.0)
    for agent, rec in recommendations:
        option = normalize_recommendation_label(rec.recommendation_label, options)
        if option in totals:
            totals[option] += weights.get(agent.id, 0.0)
    return max(totals, key=lambda option: totals[option])


def _oracle_weighted_vote(oracle: Agent, sample_question: str, recommendations: list[tuple[Agent, Recommendation]], options: list[str], options_text: str) -> str:
    scores = oracle.attribution_scores(sample_question, recommendations, include_confidence=ORACLE_INCLUDE_CONFIDENCE, options=options, options_text=options_text)
    return _weighted_vote(recommendations, scores, options)


def _run_debate(oracle: Agent,
                sample_question: str,
                recommendations: list[tuple[Agent, Recommendation]],
                options_text: str) -> Recommendation:
    with ThreadPoolExecutor(max_workers=len(recommendations)) as pool:
        futures = [(agent, pool.submit(agent.debate,
                                       sample_question,
                                       recommendations,
                                       include_confidence=ORACLE_INCLUDE_CONFIDENCE,
                                       options_text=options_text))
                   for agent, _ in recommendations]
        debated = [(agent, future.result()) for agent, future in futures]
    return oracle.synthesize(sample_question,
                             debated,
                             include_confidence=ORACLE_INCLUDE_CONFIDENCE,
                             options_text=options_text)


def _oracle_qbaf(oracle: Agent, sample_question: str, recommendations: list[tuple[Agent, Recommendation]], options: list[str], options_text: str, plot_path: str | None = None) -> str:
    winner, _ = resolve_oracle_qbaf(oracle.build_qbaf(sample_question, recommendations, include_confidence=ORACLE_INCLUDE_CONFIDENCE, options_text=options_text), options, plot_path=plot_path) # type: ignore
    return winner


def run_benchmark(num_samples: int, runs: int = 1) -> None:
    oracle = Agent(id="oracle", system_prompt=PROMPTS.ORACLE_PROMPT, model="gpt-4o-mini", max_output_tokens=MAX_OUTPUT_TOKENS, temperature=TEMPERATURE)
    samples = DATASET.load()[:num_samples]
    fieldnames = ["run", "sample_id", "ground_truth", "majority_vote", "oracle", "weighted_vote", "debate", "oracle_qbaf",
                  "majority_correct", "oracle_correct", "weighted_vote_correct", "debate_correct", "oracle_qbaf_correct"]
    results = []
    output_path = "benchmark_results.csv"
    with open(output_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for run in range(runs):
            for i, sample in enumerate(samples):
                print(f"[run {run + 1}/{runs}, sample {i + 1}/{len(samples)}]")
                options, options_text, query = _build_query(sample)

                with ThreadPoolExecutor(max_workers=len(WORKERS)) as pool:
                    futures = [(agent, pool.submit(agent.recommend, query)) for agent in WORKERS]
                    recommendations = [(agent, future.result()) for agent, future in futures]

                agent_recommendations = [(agent, normalize_recommendation_label(rec.recommendation_label, options), rec.motivation) for agent, rec in recommendations]

                oracle_answer = normalize_recommendation_label(oracle.synthesize(sample.question,
                                                                                 recommendations,
                                                                                 include_confidence=ORACLE_INCLUDE_CONFIDENCE,
                                                                                 options_text=options_text).recommendation_label, options)
                weighted_vote_answer = _oracle_weighted_vote(oracle, sample.question, recommendations, options, options_text)
                debate_answer = normalize_recommendation_label(_run_debate(oracle, sample.question, recommendations, options_text).recommendation_label, options)
                sample_id = getattr(sample, "id", i)
                oracle_qbaf_answer = _oracle_qbaf(oracle,
                                                  sample.question,
                                                  recommendations,
                                                  options,
                                                  options_text,
                                                  f"plots/oracle_qbaf_{sample_id}.png" if PLOT_ORACLE_QBAF else None)
                majority_answer = _majority_vote(agent_recommendations)

                row = {"run": run + 1,
                       "sample_id": sample_id,
                       "ground_truth": sample.answer_idx,
                       "majority_vote": majority_answer,
                       "oracle": oracle_answer,
                       "weighted_vote": weighted_vote_answer,
                       "debate": debate_answer,
                       "oracle_qbaf": oracle_qbaf_answer,
                       "majority_correct": majority_answer == sample.answer_idx,
                       "oracle_correct": oracle_answer == sample.answer_idx,
                       "weighted_vote_correct": weighted_vote_answer == sample.answer_idx,
                       "debate_correct": debate_answer == sample.answer_idx,
                       "oracle_qbaf_correct": oracle_qbaf_answer == sample.answer_idx}
                writer.writerow(row)
                csv_file.flush()
                results.append(row)
                accuracy = lambda key: sum(result[key] for result in results) / len(results)
                print(f"Oracle QBAF:   {accuracy('oracle_qbaf_correct'):.1%}")
                print(f"Weighted vote: {accuracy('weighted_vote_correct'):.1%}")
                print(f"Debate:        {accuracy('debate_correct'):.1%}")
                print(f"Oracle:        {accuracy('oracle_correct'):.1%}")
                print(f"Majority:      {accuracy('majority_correct'):.1%}")


if __name__ == "__main__":
    # main()
    run_benchmark(num_samples=50, runs=5)
