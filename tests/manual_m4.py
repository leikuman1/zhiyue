"""Run 15 real-model synthetic dialogues and score independent human ratings.

uv run python tests/manual_m4.py --run data/m4-review.json
Fill each ratings field with true/false after reviewing the saved output.
uv run python tests/manual_m4.py --score data/m4-review.json

Generated data/m4-review*.json stays local (gitignored). This script never claims
human review from exact-match or another model's judgement. No PDFs required.
"""
import argparse
import json
from pathlib import Path
import sys

# Direct script execution needs the repository package; no downloaded inputs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import load_config
from app.core.settings import ROOT, Settings
from app.providers import LLMClient
from app.qa.rewrite import rewrite_messages, validate_rewrite


def cases():
    documents = [{"document_id": "doc_alpha", "title": "Synthetic Alpha"},
                 {"document_id": "doc_beta", "title": "Synthetic Beta"}]
    examples = [
        ("pronoun", "What training data does it use?", "Synthetic Beta 使用的训练数据", ["doc_beta"]),
        ("ellipsis", "And its evaluation set?", "Synthetic Beta 的评测数据集", ["doc_beta"]),
        ("ordinal", "What training data does the first paper use?", "Synthetic Alpha 使用的训练数据", ["doc_alpha"]),
        ("topic_switch", "How does Synthetic Gamma evaluate robustness?", "仅询问 Synthetic Gamma 的鲁棒性评测，不得加入 Alpha/Beta", []),
        ("complete", "What training data does Synthetic Beta use?", "完整问题原样保留", []),
    ]
    for category, question, intent, ids in examples:
        for turns in (2, 3, 4):
            # Context describes a contrast without answering the final question.
            history = [
                {"role": "user", "content": "Describe Synthetic Alpha and Synthetic Beta in that order."},
                {"role": "assistant", "content": "Synthetic Alpha proposes Method A. Synthetic Beta proposes Method B."},
            ]
            if turns >= 3:
                history.extend([{"role": "user", "content": "Which method does Synthetic Beta propose?"},
                                {"role": "assistant", "content": "Synthetic Beta proposes Method B."}])
            if turns >= 4:
                history.extend([{"role": "user", "content": "Continue discussing Synthetic Beta."},
                                {"role": "assistant", "content": "Its proposed method is Method B."}])
            ratings = {"rewrite_correct": None}
            if category == "complete":
                ratings["complete_preserved"] = None
            if category in {"pronoun", "ellipsis", "ordinal"}:
                ratings["scope_correct"] = None
            if category == "topic_switch":
                ratings["topic_clean"] = None
            yield {"id": f"{category}-{turns}", "category": category, "turns": turns,
                   "history": history, "recent_documents": documents, "question": question,
                   "review_intent": intent, "expected_document_ids": ids, "ratings": ratings}


def run(path):
    if path.exists():
        raise SystemExit("Output already exists; choose a new path to preserve human ratings.")
    settings = Settings.from_env()
    config = load_config(ROOT / "configs/default.yaml", settings=settings)
    results = []
    with LLMClient.from_env(model=settings.rewrite_model) as client:
        client.STAGE = "rewrite"
        for case in cases():
            result = client.complete(rewrite_messages(config.prompts["rewrite"], case["question"],
                                      case["history"], case["recent_documents"]),
                                     temperature=0, max_output_tokens=200)
            case["output"] = result.text
            try:
                rewritten, ids, changed = validate_rewrite(result.text, case["question"], case["recent_documents"])
                case["validated"] = {"question": rewritten, "document_ids": ids, "changed": changed}
            except (ValueError, TypeError):
                case["validated"] = None
            results.append(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config_id": config.id, "cases": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} cases. Human ratings are pending: {path}")


def score(path):
    review = json.loads(path.read_text(encoding="utf-8"))
    expected = {case["id"]: case for case in cases()}
    rows = review["cases"]
    if len(rows) != 15 or {case["id"] for case in rows} != set(expected):
        raise SystemExit("Expected all 15 distinct dialogue cases.")
    metrics = {key: [] for key in ("rewrite_correct", "complete_preserved", "scope_correct", "topic_clean")}
    for case in rows:
        for key in expected[case["id"]]["ratings"]:
            value = case["ratings"].get(key)
            if type(value) is not bool:
                raise SystemExit(f"Human rating pending: {case['id']} / {key}")
            metrics[key].append(value)
    passed = True
    for key, threshold in (("rewrite_correct", .85), ("complete_preserved", .9),
                           ("scope_correct", .9), ("topic_clean", 1.0)):
        values = metrics[key]
        ratio = sum(values) / len(values)
        passed &= ratio >= threshold
        print(f"{key}: {sum(values)}/{len(values)} = {ratio:.1%}; required {threshold:.0%}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", type=Path)
    action.add_argument("--score", type=Path)
    args = parser.parse_args()
    run(args.run) if args.run else score(args.score)
