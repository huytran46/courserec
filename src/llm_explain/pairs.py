"""Blind paired hand-label sheet: the same paths explained by the strict and the plain writer prompt.
Kept apart from report.py on purpose: report.py is part of the gate fingerprint."""
from __future__ import annotations

import random
from collections import Counter

from .report import explanation_flagged, pick_for_labeling, split_ids

PROMPTS = ("strict", "plain")
FIELDS = ["row_id", "group", "path_facts", "explanation", "human_has_unsupported", "notes"]


def pick_ids(strict_rows, n_paths=20, seed=0):
    """Round-robin over groups, excluding the dev and gate-validation examples."""
    used = set(split_ids(strict_rows)[0]) | set(split_ids(strict_rows)[1])
    return [r["example_id"] for r in pick_for_labeling([r for r in strict_rows if r["example_id"] not in used],
                                                       n=n_paths, seed=seed)]


def build(strict_rows, plain_rows, ids, seed=0):
    """-> (sheet rows without the prompt name, key row_id -> (example_id, prompt)). Row order is shuffled."""
    by = {"strict": {r["example_id"]: r for r in strict_rows}, "plain": {r["example_id"]: r for r in plain_rows}}
    items = [(i, p) for i in ids for p in PROMPTS]
    random.Random(seed).shuffle(items)
    sheet, key = [], {}
    for k, (i, p) in enumerate(items, 1):
        r = by[p][i]
        sheet.append({"row_id": k, "group": r["group"], "path_facts": r["path_facts"],
                      "explanation": r["explanation"], "human_has_unsupported": "", "notes": ""})
        key[str(k)] = [i, p]
    return sheet, key


def score(sheet, key, strict_rows, plain_rows):
    """Per prompt: share of explanations a human found unsupported, share the checker flagged, agreement."""
    by = {"strict": {r["example_id"]: r for r in strict_rows}, "plain": {r["example_id"]: r for r in plain_rows}}
    cells = {p: Counter() for p in PROMPTS}
    for s in sheet:
        i, p = key[str(s["row_id"])]
        r = by[p][i]
        if s["explanation"].replace("\r\n", "\n") != r["explanation"].replace("\r\n", "\n"):
            raise ValueError(f"explanation differs from results: row {s['row_id']}")
        v = s["human_has_unsupported"].strip().lower()
        if v not in ("true", "false"):
            raise ValueError(f"human_has_unsupported must be true/false: row {s['row_id']}: {v!r}")
        h, f = v == "true", explanation_flagged(r)
        c = cells[p]
        c["n"] += 1
        c["human_unsupported"] += h
        c["checker_flagged"] += bool(f)
        c["agree"] += f is not None and f == h
    return {p: {**dict(c), "human_unsupported_rate": c["human_unsupported"] / c["n"] if c["n"] else None,
                "checker_agreement": c["agree"] / c["n"] if c["n"] else None} for p, c in cells.items()}
