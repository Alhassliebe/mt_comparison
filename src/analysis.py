"""Analyses of the traces for Task 5: thinking of C, behaviour of the agent D/D0."""

from collections import Counter

import pandas as pd


def thinking_stats(outputs: list[dict], seg_ids_by_type: dict[str, set]) -> pd.DataFrame:
    """Per text type: outputs cut before the answer, generated tokens, length of the thinking (in words)."""
    rows = []
    for text_type, ids in seg_ids_by_type.items():
        outs = [o for o in outputs if o["id"] in ids]
        rows.append({"text_type": text_type, "n": len(outs),
                     "truncated": sum(bool((o.get("trace") or {}).get("truncated")) for o in outs),
                     "empty_answer": sum(not o["hyp"].strip() for o in outs),
                     "mean_tokens": sum(o["gen_tokens"] or 0 for o in outs) / max(len(outs), 1),
                     "mean_thinking_words": sum(len((o.get("trace") or {}).get("thinking", "").split())
                                                for o in outs) / max(len(outs), 1)})
    return pd.DataFrame(rows)


def agent_stats(outputs: list[dict], seg_ids_by_type: dict[str, set]) -> pd.DataFrame:
    """Per text type: how often the agent refines, accepts or rejects a candidate, and changes the draft."""
    rows = []
    for text_type, ids in seg_ids_by_type.items():
        traces = [o["trace"] for o in outputs if o["id"] in ids and o.get("trace")]
        rounds = [r for t in traces for r in t["rounds"]]
        outcomes = Counter(r.get("outcome", "no_refinement") for r in rounds if r["decision"] == "refine")
        rows.append({"text_type": text_type, "n": len(traces),
                     "changed": sum(t["changed"] for t in traces),
                     "rounds_run": len(rounds),
                     "refine_decisions": sum(r["decision"] == "refine" for r in rounds),
                     "accepted": outcomes["accepted"], "rejected_by_qe": outcomes["rejected_by_qe"],
                     "rejected_empty": outcomes["rejected_empty"],
                     "critic_parse_failed": sum(r["parse_failed"] for r in rounds),
                     "critic_no_error": sum(r["errors"] == [] for r in rounds),
                     "mean_qe_draft": _mean([t.get("qe_draft") for t in traces])})
    return pd.DataFrame(rows)


def error_categories(outputs: list[dict], first_round_only: bool = True) -> pd.DataFrame:
    """Categories and severities of the errors listed by the critic."""
    counts = Counter()
    for o in outputs:
        rounds = (o.get("trace") or {}).get("rounds", [])
        for r in rounds[:1] if first_round_only else rounds:
            for e in r["errors"] or []:
                counts[(str(e.get("category", "?")).lower(), str(e.get("severity", "?")).lower())] += 1
    return pd.DataFrame([{"category": c, "severity": s, "count": n} for (c, s), n in counts.most_common()])


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
