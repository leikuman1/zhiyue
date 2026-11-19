"""Deterministic M7 scores and record statistics; missing labels stay None.

Recall@30 is a *case hit*, not the fraction of gold passages recovered. MRR
uses the same reranked top six as Hit@6 (record order is authoritative).
"""
from __future__ import annotations

from difflib import SequenceMatcher
import math
import unicodedata

VERDICT_SCORES = {"yes": 1.0, "partial": 0.5, "no": 0.0}
SCORE_NAMES = (
    "recall_at_30", "hit_at_6", "mrr", "citation_accuracy", "no_citation_rate",
    "refusal_rate", "unanswerable_refusal_rate", "answerable_false_refusal_rate",
    "coverage", "cell_accuracy",
)


def normalize_quote(text: str) -> str:
    """NFKC/casefold, discard soft hyphens, punctuation and whitespace.

    This tolerates PDF line wraps, ligatures, and hyphenation, but never uses
    unordered word overlap or model-based similarity.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if c.isalnum())


def evidence_matches(chunk: dict, gold: dict) -> bool:
    """Same document, inclusive page overlap, and quote's main contiguous text.

    Quotes shorter than 20 normalized characters must match in full. Longer
    quotes require a contiguous match covering at least 80% of the quote.
    Empty quotes cannot match. These constants define the deterministic rule.
    """
    if str(chunk.get("document_id")) != str(gold.get("document_id")):
        return False
    if chunk.get("document_id") is None or gold.get("document_id") is None:
        return False
    pages = [chunk.get("page_start"), chunk.get("page_end"),
             gold.get("page_start"), gold.get("page_end")]
    if any(type(p) is not int or p < 1 for p in pages):
        return False
    a, b, c, d = pages
    if a > b or c > d or max(a, c) > min(b, d):
        return False
    quote, text = normalize_quote(gold.get("quote") or ""), normalize_quote(chunk.get("text") or "")
    if not quote:
        return False
    if quote in text:
        return True
    if len(quote) < 20:
        return False
    matched = SequenceMatcher(None, quote, text, autojunk=False).find_longest_match().size
    return matched >= math.ceil(len(quote) * 0.8)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def score_case(case: dict, record: dict, chunks: dict[str, dict], judgment: dict) -> dict:
    """Score one raw qa_record; invalid/missing judgments are never full credit.

    Missing chunk IDs are misses. Citations with role=related are excluded;
    repeated references to one chunk count once. No evidence citations means
    undefined citation accuracy. no_citation follows the persisted degraded flag.
    """
    from app.evaluation.judge import validate_judgment

    gold = case.get("gold_evidence") or []
    by_id = {str(k): v for k, v in chunks.items()}

    def hit(chunk_id):
        chunk = by_id.get(str(chunk_id))
        return bool(chunk and any(evidence_matches(chunk, g) for g in gold))

    retrieved = (record.get("retrieved") or [])[:30]
    reranked = (record.get("reranked") or [])[:6]
    first = next((i for i, row in enumerate(reranked, 1) if hit(row["chunk_id"])), None)
    cited = {str(c["chunk_id"]) for c in record.get("citations") or [] if c.get("role", "evidence") != "related"}
    refused = float(bool(record.get("refused")))
    answerable = case.get("answerable")
    scores = {
        "recall_at_30": float(any(hit(r["chunk_id"]) for r in retrieved)) if gold else None,
        "hit_at_6": float(first is not None) if gold else None,
        "mrr": (1.0 / first if first else 0.0) if gold else None,
        "citation_accuracy": _mean([float(hit(cid)) for cid in cited]) if gold else None,
        "no_citation_rate": float("no_citation" in (record.get("degraded") or [])),
        "refusal_rate": refused,
        "unanswerable_refusal_rate": refused if answerable is False else None,
        "answerable_false_refusal_rate": refused if answerable is True else None,
        "coverage": None,
        "cell_accuracy": None,
    }
    if judgment:
        valid = validate_judgment(case, judgment)
        scores["coverage"] = _mean([VERDICT_SCORES[p["verdict"]] for p in valid["key_points"]])
        scores["cell_accuracy"] = _mean([VERDICT_SCORES[c["verdict"]] for c in valid["cells"]])
    return scores


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation, rank=(n-1)*q; empty input is undefined."""
    if not 0 <= q <= 1:
        raise ValueError("Percentile must be between zero and one")
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _numeric(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _model_map(config):
    """Accept stage->model or a resolved business config; llm means generation."""
    result = {}
    for stage, value in (config or {}).items():
        name = value.get("model") if isinstance(value, dict) else value
        if isinstance(name, str) and name:
            result["llm" if stage == "generation" else stage] = name
    rerank = (config or {}).get("retrieval", {})
    if isinstance(rerank, dict):
        name = rerank.get("rerank", {}).get("model")
        if isinstance(name, str) and name:
            result["rerank"] = name
    return result


def aggregate_records(records: list[dict], models_by_config: dict | None = None) -> dict:
    """Shared statistics for evaluation and observability.

    QA usage is {stage: {token_counter: int}}, without model IDs. Resolve these
    using models_by_config[config_id] or record['config'] (snapshot.content),
    optionally overridden by record['models'] (stage->model). Missing IDs use
    unknown:<stage>.
    Preserve provider counter names, never add input/output to total_tokens.
    Token averages use *all questions* as denominator, including skipped stages;
    absent counters are not fabricated. Timings use only observed stage values.
    """
    count = len(records)
    timings, totals, flags = {}, {}, {}
    refused_count = degraded_count = 0
    unknown_stages = set()
    for record in records:
        refused_count += bool(record.get("refused"))
        degraded = set(record.get("degraded") or [])
        degraded_count += bool(degraded)
        for flag in degraded:
            flags[flag] = flags.get(flag, 0) + 1
        for stage, value in (record.get("timings") or {}).items():
            if _numeric(value):
                timings.setdefault(stage, []).append(value)
        mapping = _model_map((models_by_config or {}).get(record.get("config_id"), {}))
        mapping.update(_model_map(record.get("config")))
        mapping.update(_model_map(record.get("models")))
        for stage, counters in (record.get("usage") or {}).items():
            if not isinstance(counters, dict) or not counters:
                continue
            model = mapping.get(stage, "unknown:" + stage)
            if stage not in mapping:
                unknown_stages.add(stage)
            for key, value in counters.items():
                if type(value) is int and value >= 0:
                    target = totals.setdefault(model, {})
                    target[key] = target.get(key, 0) + value
    return {
        "count": count,
        "refusal_rate": refused_count / count if count else None,
        "degraded_rate": degraded_count / count if count else None,
        "degraded_rates": {k: v / count for k, v in sorted(flags.items())},
        "timings": {stage: {"count": len(values), "p50": percentile(values, .5),
                            "p95": percentile(values, .95)} for stage, values in sorted(timings.items())},
        "usage": {model: {"total": counters, "per_question": {k: v / count for k, v in counters.items()}}
                  for model, counters in sorted(totals.items())},
        "usage_unknown_stages": sorted(unknown_stages),
    }


def aggregate(results: list[dict]) -> dict:
    """Macro averages excluding None, with explicit labeled denominators.

    Each row contains scores and record, and may supply models (stage mapping
    or resolved business config) to identify the raw QA usage counters.
    """
    records = []
    for result in results:
        record = dict(result["record"])
        if "models" in result:
            record["models"] = result["models"]
        records.append(record)
    summary = aggregate_records(records)
    summary["scores"] = {key: _mean([r["scores"].get(key) for r in results]) for key in SCORE_NAMES}
    summary["score_counts"] = {key: sum(r["scores"].get(key) is not None for r in results) for key in SCORE_NAMES}
    return summary
