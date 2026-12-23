import pytest
from llm_explain import pairs


def row(i, g, text, flagged=False):
    return {"example_id": i, "group": g, "path_facts": "f", "explanation": text, "flag_wording": flagged,
            "claims": [{"label": "supported"}]}


def mk(n=60):
    gs = ["co_learner", "concept", "teacher", "school"]
    return ([row(i, gs[i % 4], f"s{i}") for i in range(n)], [row(i, gs[i % 4], f"p{i}", True) for i in range(n)])


def test_pick_ids_excludes_dev_and_val_and_balances():
    s, _ = mk()
    ids = pairs.pick_ids(s, 8)
    assert len(ids) == len(set(ids)) == 8
    from llm_explain.report import split_ids
    dev, val = split_ids(s)
    assert not set(ids) & (set(dev) | set(val))


def test_build_is_blind_and_score_uses_key():
    s, p = mk()
    ids = pairs.pick_ids(s, 4)
    sheet, key = pairs.build(s, p, ids)
    assert len(sheet) == 8 and "prompt" not in sheet[0]
    for r in sheet:
        r["human_has_unsupported"] = "true" if r["explanation"].startswith("p") else "false"
    out = pairs.score(sheet, key, s, p)
    assert out["plain"]["human_unsupported_rate"] == 1.0 and out["strict"]["human_unsupported_rate"] == 0.0
    assert out["plain"]["checker_agreement"] == 1.0 and out["strict"]["checker_agreement"] == 1.0


def test_score_rejects_bad_label():
    s, p = mk()
    sheet, key = pairs.build(s, p, pairs.pick_ids(s, 2))
    with pytest.raises(ValueError):
        pairs.score(sheet, key, s, p)
