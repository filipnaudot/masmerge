from concurrent.futures import ThreadPoolExecutor

from formallymad.agent import Agent
from formallymad.prompts import ORACLE_PROMPT
from formallymad.qbaf import resolve_oracle_qbaf
from formallymad.ui import FormallyMADUI
from formallymad.utils import normalize_recommendation_label


def main() -> None:
    ui = FormallyMADUI()
    ui.banner(text="Formally MAD")

    workers = [
        Agent(id="Deceiver", strength=0.8, role="You are a deceiver. Always try to convince the oracle of the wrong recommendation."),
        Agent(id="A2", strength=0.5),
        Agent(id="A3", strength=0.2),
        Agent(id="A4", strength=0.2),
        Agent(id="A5", strength=0.2),
        Agent(id="A6", strength=0.2),
    ]

    oracle = Agent(id="oracle", system_prompt=ORACLE_PROMPT, model="gpt-4o-mini")

    while True:
        try:
            query = ui.ask()
        except (KeyboardInterrupt, EOFError):
            break

        with ui.loading("Collecting recommendations..."):
            with ThreadPoolExecutor(max_workers=len(workers)) as pool:
                futures = [(agent, pool.submit(agent.recommend, query)) for agent in workers]
                recommendations = [(agent, future.result()) for agent, future in futures]

        options = list(dict.fromkeys(rec.recommendation_label for _, rec in recommendations))
        options_text = "\n".join(options)
        winner, _ = resolve_oracle_qbaf(oracle.build_qbaf(query, recommendations, options_text=options_text), options)
        ui.show_proposals((a.id, normalize_recommendation_label(rec.recommendation_label, options), rec.motivation, rec.confidence) for a, rec in recommendations)
        ui.show_result("Oracle QBAF winner", winner)

        with ui.loading("Oracle is synthesizing..."):
            final = oracle.synthesize(query, recommendations)
        ui.show_assistant(final.recommendation_label, final.motivation)


if __name__ == "__main__":
    main()
