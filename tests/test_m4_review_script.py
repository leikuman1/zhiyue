"""Human quality acceptance must not silently pass pending or failing ratings."""
import json

import pytest

from manual_m4 import cases, score


def review_file(tmp_path, ratings):
    rows = list(cases())
    for case in rows:
        case["ratings"] = {key: ratings for key in case["ratings"]}
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"cases": rows}), encoding="utf-8")
    return path


def test_fifteen_distinct_two_to_four_turn_dialogues():
    rows = list(cases())
    assert len(rows) == len({row["id"] for row in rows}) == 15
    assert {row["turns"] for row in rows} == {2, 3, 4}
    assert all(len(row["history"]) // 2 + 1 == row["turns"] for row in rows)


def test_pending_human_ratings_cannot_pass(tmp_path):
    with pytest.raises(SystemExit, match="Human rating pending"):
        score(review_file(tmp_path, None))


@pytest.mark.parametrize("value,code", [(True, 0), (False, 1)])
def test_human_scores_enforce_thresholds(tmp_path, value, code):
    with pytest.raises(SystemExit) as result:
        score(review_file(tmp_path, value))
    assert result.value.code == code
