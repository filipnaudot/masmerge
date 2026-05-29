from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, Field
from qbaf import QBAFramework

from formallymad.utils import normalize_recommendation_label


class QBAFRelation(BaseModel):
    source: str
    target: str
    kind: Literal["attack", "support"]


class QBAFStrength(BaseModel):
    argument: str
    strength: float


class OracleQBAF(BaseModel):
    strengths: list[QBAFStrength] = Field(description="Initial strengths in [0, 1] for worker arguments only. Option/topic arguments are fixed at 0.5.")
    relations: list[QBAFRelation] = Field(description="Attack and support relations between agents and options.")


def normalize_attribution_strengths(scores: dict[str, float]) -> dict[str, float]:
    values = list(scores.values())
    min_val, max_val = min(values), max(values)
    if max_val == min_val:
        return {k: 0.5 for k in scores}
    return {k: (v - min_val) / (max_val - min_val) for k, v in scores.items()}


def resolve_oracle_qbaf(oracle_qbaf: OracleQBAF, options: list[str], *, semantics: str = "QuadraticEnergy_model", plot_path: str | None = None) -> tuple[str, dict[str, float]]:
    option_set = set(options)
    strength_by_arg = {arg: entry.strength for entry in oracle_qbaf.strengths
                       if (arg := normalize_recommendation_label(entry.argument, options)) not in option_set}
    relations = [QBAFRelation(source=normalize_recommendation_label(rel.source, options),
                              target=normalize_recommendation_label(rel.target, options),
                              kind=rel.kind)
                 for rel in oracle_qbaf.relations]
    args = list(dict.fromkeys(options + list(strength_by_arg) + [rel.source for rel in relations] + [rel.target for rel in relations]))
    strengths = [0.5 if arg in option_set else min(1.0, max(0.0, strength_by_arg.get(arg, 0.5))) for arg in args]
    attacks = [(rel.source, rel.target) for rel in relations if rel.kind == "attack" and rel.source in args and rel.target in args]
    supports = [(rel.source, rel.target) for rel in relations if rel.kind == "support" and rel.source in args and rel.target in args]
    qbaf = QBAFramework(args, strengths, attacks, supports, semantics=semantics)
    if plot_path is not None:
        from qbaf_visualizer.Visualizer import visualize
        import matplotlib.pyplot as plt
        Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
        visualize(qbaf, with_fs=True, round_to=3)
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()
    option_strengths = {option: cast(float, qbaf.final_strengths.get(option, 0.0)) for option in options}
    return max(options, key=lambda option: option_strengths[option]), option_strengths
