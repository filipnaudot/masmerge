from formallymad.qbaf import OracleQBAF, QBAFRelation, QBAFStrength, normalize_attribution_strengths, resolve_oracle_qbaf


def test_normalize_attribution_strengths_handles_equal_scores() -> None:
    assert normalize_attribution_strengths({"a": 2.0, "b": 2.0}) == {"a": 0.5, "b": 0.5}


def test_resolve_oracle_qbaf_selects_supported_option() -> None:
    oracle_qbaf = OracleQBAF(strengths=[QBAFStrength(argument="Agent1", strength=0.9)],
                             relations=[QBAFRelation(source="Agent1", target="A", kind="support")])
    winner, strengths = resolve_oracle_qbaf(oracle_qbaf, ["A", "B"])
    assert winner == "A"
    assert strengths["A"] > strengths["B"]


def test_resolve_oracle_qbaf_ignores_oracle_supplied_option_strengths() -> None:
    oracle_qbaf = OracleQBAF(strengths=[QBAFStrength(argument="A", strength=2.0), QBAFStrength(argument="B", strength=-1.0)], relations=[])
    winner, strengths = resolve_oracle_qbaf(oracle_qbaf, ["A", "B"])
    assert winner == "A"
    assert strengths["A"] == 0.5
    assert strengths["B"] == 0.5


def test_resolve_oracle_qbaf_normalizes_label_prefixed_endpoints() -> None:
    oracle_qbaf = OracleQBAF(strengths=[QBAFStrength(argument="Agent1", strength=0.9)],
                             relations=[QBAFRelation(source="Agent1", target="A. Alpha", kind="support")])
    winner, strengths = resolve_oracle_qbaf(oracle_qbaf, ["A", "B"])
    assert winner == "A"
    assert strengths["A"] > strengths["B"]
