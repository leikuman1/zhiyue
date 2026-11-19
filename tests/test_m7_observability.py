"""M7 日常可观测真实 PostgreSQL 验收；复用隔离 schema / API fixture。"""
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from psycopg.types.json import Jsonb

from app.api import observability
from app.core.ids import new_id
from test_ingest_api import api

NOW = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
CFG_A = "cfg_" + "a" * 64
CFG_B = "cfg_" + "b" * 64


@pytest.fixture
def observed(api, monkeypatch):
    client, kb, _, connect, app = api
    # main.py 由集成方修改；此测试可在集成前后独立运行。
    if not any(getattr(route, "path", None) == "/stats" for route in app.routes):
        app.include_router(observability.router)
    monkeypatch.setattr(observability, "_now", lambda: NOW)
    other_kb = client.post("/kbs", json={"name": "Other knowledge base"}).json()["id"]
    sessions = {}
    with connect() as conn:
        for cfg, model in ((CFG_A, "model-a"), (CFG_B, "model-b")):
            conn.execute("INSERT INTO config(id,content,prompts) VALUES (%s,%s,'{}')", (cfg, Jsonb({
                "embedding": {"provider": "embed-provider", "model": "embed-model"},
                "retrieval": {"rerank": {"provider": "rank-provider", "model": "rank-model"}},
                "generation": {"provider": "llm-provider", "model": model},
                "rewrite": {"provider": "llm-provider", "model": model},
                "sufficiency": {"provider": "llm-provider", "model": model},
            })))
        for kid in (kb, other_kb):
            sid = new_id()
            sessions[kid] = sid
            conn.execute("INSERT INTO session(id,kb_id) VALUES (%s,%s)", (sid, kid))

    def add(at=None, *, kid=kb, cfg=CFG_A, refused=False, degraded=None,
            timings=None, usage=None, error=None):
        at = at if at is not None else NOW - timedelta(hours=1)
        milliseconds = int(at.timestamp() * 1000)
        # 固定创建时刻，保留 UUIDv7 的版本/variant 和随机尾部。
        record = UUID(int=(milliseconds << 80) | (new_id().int & ((1 << 80) - 1)))
        with connect() as conn:
            conn.execute("""INSERT INTO qa_record(id,request_id,session_id,config_id,question_raw,
                refused,degraded,timings,usage,error) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (record, str(new_id()), sessions.get(kid), cfg, "Synthetic M7 question", refused,
                 Jsonb(degraded or []), Jsonb(timings or {}), Jsonb(usage or {}), error))
        return str(record)

    return client, kb, other_kb, add


def test_empty_results_and_request_id(observed):
    client, _, _, _ = observed
    response = client.get("/qa_records")
    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0, "limit": 50, "offset": 0}
    assert UUID(response.headers["X-Request-ID"]).version == 7
    for window in ("24h", "7d"):
        response = client.get("/stats", params={"window": window})
        assert response.status_code == 200
        result = response.json()
        assert result["window"] == window
        assert result["question_count"] == result["refused_count"] == result["degraded_count"] == 0
        assert result["refusal_rate"] == result["degraded_rate"] == 0
        assert result["degraded_by_reason"] == result["timings"] == {}
        assert result["usage"] == []
        assert UUID(response.headers["X-Request-ID"]).version == 7


def test_records_filter_intersection_and_original_ids(observed):
    client, kb, other_kb, add = observed
    target = add(refused=True, degraded=["rewrite_failed", "no_citation"])
    add(kid=other_kb, refused=True, degraded=["rewrite_failed"])
    add(cfg=CFG_B, refused=True, degraded=["rewrite_failed"])
    add(refused=False, degraded=["rewrite_failed"])
    add(refused=True, degraded=["rerank_failed"])
    add(NOW - timedelta(days=2), refused=True, degraded=["rewrite_failed"])
    add(NOW, refused=True, degraded=["rewrite_failed"])
    params = {"start_time": (NOW - timedelta(days=1)).isoformat(), "end_time": NOW.isoformat(),
              "kb_id": kb, "refused": "true", "degraded": "rewrite_failed", "config_id": CFG_A}
    result = client.get("/qa_records", params=params).json()
    assert result["total"] == 1
    row = result["items"][0]
    assert row["id"] == target and UUID(row["id"]).version == 7
    assert row["config_id"] == CFG_A
    assert row["question_raw"] == "Synthetic M7 question"
    assert row["degraded"] == ["rewrite_failed", "no_citation"]
    assert datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")) == NOW - timedelta(hours=1)
    params["degraded"] = "no_citation"
    assert client.get("/qa_records", params=params).json()["total"] == 1


def test_false_refused_and_sessionless_records(observed):
    client, kb, _, add = observed
    record = add(refused=False)
    orphan = add(kid=None, refused=False, error="retrieval_failed")
    add(refused=True)
    result = client.get("/qa_records", params={"refused": "false"}).json()
    assert {r["id"] for r in result["items"]} == {record, orphan}
    result = client.get("/qa_records", params={"refused": "false", "kb_id": kb}).json()
    assert [r["id"] for r in result["items"]] == [record]
    assert client.get("/qa_records", params={"kb_id": str(new_id())}).json()["total"] == 0


def test_time_boundaries_timezone_and_microseconds(observed):
    client, _, _, add = observed
    start = NOW - timedelta(hours=2)
    included = add(start)
    middle = add(start + timedelta(milliseconds=1))
    add(start - timedelta(milliseconds=1))
    add(NOW)
    params = {"start_time": start.astimezone(timezone(timedelta(hours=8))).isoformat(),
              "end_time": NOW.isoformat()}
    result = client.get("/qa_records", params=params).json()
    assert {r["id"] for r in result["items"]} == {included, middle}
    params["start_time"] = (start + timedelta(microseconds=1)).isoformat()
    params["end_time"] = (start + timedelta(milliseconds=1, microseconds=1)).isoformat()
    assert [r["id"] for r in client.get("/qa_records", params=params).json()["items"]] == [middle]
    assert client.get("/qa_records", params={"end_time": "1969-01-01T00:00:00Z"}).json()["total"] == 0


def test_pagination_is_stable_and_preserves_total(observed):
    client, _, _, add = observed
    # 相同时间戳仍按完整 UUID 稳定排序。
    records = sorted([add() for _ in range(5)], reverse=True)
    pages = [client.get("/qa_records", params={"limit": 2, "offset": offset}).json() for offset in (0, 2, 4, 8)]
    assert all(page["total"] == 5 and page["limit"] == 2 for page in pages)
    assert [r["id"] for page in pages for r in page["items"]] == records
    assert pages[-1]["items"] == []
    assert len(client.get("/qa_records", params={"limit": 200}).json()["items"]) == 5


@pytest.mark.parametrize("params", [
    {"limit": 0}, {"limit": 201}, {"limit": "1.5"}, {"offset": -1}, {"offset": "bad"},
    {"offset": 1_000_001},
    {"kb_id": "kb_bad"}, {"refused": "perhaps"}, {"degraded": "true"},
    {"degraded": "rerank_failed' OR 1=1 --"}, {"config_id": "default"},
    {"config_id": "cfg_" + "A" * 64}, {"start_time": "bad"},
    {"start_time": "2026-11-19T00:00:00"}, {"end_time": "2026-11-19T00:00:00"},
    {"start_time": NOW.isoformat(), "end_time": NOW.isoformat()},
    {"start_time": NOW.isoformat(), "end_time": (NOW - timedelta(days=1)).isoformat()},
])
def test_records_validation(observed, params):
    response = observed[0].get("/qa_records", params=params)
    assert response.status_code == 422, response.text
    assert response.headers["X-Request-ID"]


@pytest.mark.parametrize("params", [{"window": "30d"}, {"window": ""}, {"kb_id": "bad"}, {"config_id": "bad"}])
def test_stats_validation(observed, params):
    response = observed[0].get("/stats", params=params)
    assert response.status_code == 422, response.text
    assert response.headers["X-Request-ID"]


def test_stats_rates_percentiles_and_model_usage(observed):
    client, _, _, add = observed
    add(refused=True, degraded=["rewrite_failed", "no_citation", "no_citation"],
        timings={"retrieve": 10, "generate": 100}, usage={
            "embedding": {"total_tokens": 4},
            "rerank": {"total_tokens": 8},
            "rewrite": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "sufficiency": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
            "llm": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
        })
    add(degraded=["no_citation"], timings={"retrieve": 30, "generate": 300},
        usage={"llm": {"prompt_tokens": 40, "completion_tokens": 6, "total_tokens": 46}})
    add(cfg=CFG_B, timings={"retrieve": 50}, usage={"llm": {"total_tokens": 100}})
    # 失败/无会话问答也计入分母；缺失阶段不补零。
    add(kid=None, error="retrieval_failed", timings={"retrieve": 70})
    result = client.get("/stats").json()
    assert result["question_count"] == 4
    assert result["refused_count"] == 1 and result["refusal_rate"] == 0.25
    assert result["degraded_count"] == 2 and result["degraded_rate"] == 0.5
    assert result["degraded_by_reason"] == {
        "rewrite_failed": {"count": 1, "rate": 0.25}, "no_citation": {"count": 2, "rate": 0.5}}
    assert result["timings"]["retrieve"] == {"count": 4, "p50_ms": 40.0, "p95_ms": pytest.approx(67.0)}
    assert result["timings"]["generate"] == {"count": 2, "p50_ms": 200.0, "p95_ms": 290.0}
    usage = {(row["provider"], row["model"]): row for row in result["usage"]}
    model = usage[("llm-provider", "model-a")]
    assert model["totals"] == {"prompt_tokens": 100, "completion_tokens": 16, "total_tokens": 116}
    assert model["per_question"] == {"prompt_tokens": 25, "completion_tokens": 4, "total_tokens": 29}
    assert model["reported_questions"] == {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 2}
    assert usage[("llm-provider", "model-b")]["totals"] == {"total_tokens": 100}
    assert usage[("embed-provider", "embed-model")]["per_question"] == {"total_tokens": 1}
    assert usage[("rank-provider", "rank-model")]["totals"] == {"total_tokens": 8}
    assert len(usage) == 4


def test_stats_windows_boundaries_and_filters(observed):
    client, kb, other_kb, add = observed
    add(NOW - timedelta(hours=24), refused=True)
    add(NOW - timedelta(hours=24, milliseconds=1), degraded=["no_citation"])
    add(NOW - timedelta(days=7), refused=True)
    add(NOW - timedelta(days=7, milliseconds=1), refused=True)
    add(NOW, refused=True)
    add(NOW + timedelta(hours=1), refused=True)
    add(kid=other_kb, cfg=CFG_B)
    add(kid=None, cfg=CFG_B)
    day = client.get("/stats").json()
    week = client.get("/stats", params={"window": "7d"}).json()
    assert day["question_count"] == 3 and day["refusal_rate"] == pytest.approx(1 / 3)
    assert week["question_count"] == 5 and week["refusal_rate"] == 0.4
    assert week["degraded_rate"] == 0.2
    result = client.get("/stats", params={"window": "7d", "kb_id": kb, "config_id": CFG_A}).json()
    assert result["question_count"] == 3
    assert result["refusal_rate"] == pytest.approx(2 / 3)
    assert client.get("/stats", params={"kb_id": kb, "config_id": CFG_B}).json()["question_count"] == 0
    assert client.get("/stats", params={"config_id": CFG_B}).json()["question_count"] == 2
    assert datetime.fromisoformat(day["end_time"].replace("Z", "+00:00")) == NOW
    assert datetime.fromisoformat(week["start_time"].replace("Z", "+00:00")) == NOW - timedelta(days=7)


def test_invalid_or_missing_measurements_are_not_invented(observed):
    client, _, _, add = observed
    add(timings={"retrieve": 0, "generate": "unknown", "rerank": -1, "sufficiency": None},
        usage={"llm": {"total_tokens": 0, "bad": "x", "negative": -1, "fractional": 1.5,
                       "flag": True}, "embedding": {}, "unknown": {"total_tokens": 2}, "broken": None})
    result = client.get("/stats").json()
    assert result["timings"] == {"retrieve": {"count": 1, "p50_ms": 0, "p95_ms": 0}}
    usage = {row["model"]: row for row in result["usage"]}
    assert usage["model-a"]["totals"] == {"total_tokens": 0}
    assert usage["model-a"]["reported_questions"] == {"total_tokens": 1}
    assert usage[None]["totals"] == {"total_tokens": 2}
    assert len(usage) == 2
