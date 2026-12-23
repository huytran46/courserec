"""Plain (control) writer prompt: the same facts, but no "use only / add nothing" constraint.
Kept apart from prompts.py on purpose: prompts.py is part of the gate fingerprint (run.fingerprint)."""
from .prompts import fact_lines, mention


def writer(facts_):
    return (f"You write short explanations for a course recommender. In 1-2 sentences, explain to learner "
            f"[{facts_['target']}] why course {mention(facts_, facts_['final'])} is recommended.\n"
            "Here is what the system found in its knowledge graph for this recommendation.\n"
            "Every time you mention an entity, write its code in square brackets followed by its name, "
            "exactly as in the facts.\n"
            "Write in English. Keep entity names exactly as given.\n\nFacts:\n" + fact_lines(facts_))
