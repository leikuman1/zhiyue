"""M7 日常可观测；挂载 router 即可复用现有连接依赖与请求追踪。"""
from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import AwareDatetime

from app.api.ingest import connection

router = APIRouter()

Degradation = Literal[
    "rerank_failed", "invalid_citation_removed", "no_citation", "generation_failed",
    "rewrite_failed", "sufficiency_failed", "plan_failed", "cross_paper_citation_removed",
]
ConfigID = Annotated[str, Query(pattern=r"^cfg_[0-9a-f]{64}$")]

# qa_record 没有 created_at；M0 的 UUIDv7 高 48 位是创建时的 Unix 毫秒。
CREATED_AT = "to_timestamp(('x' || left(replace(q.id::text, '-', ''), 12))::bit(48)::bigint / 1000.0)"


def _now():
    return datetime.now(timezone.utc)


def _time_bound(value: datetime) -> UUID:
    # 毫秒级 ID 与任意微秒精度查询边界比较时向上取整，避免纳入边界前的记录。
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delta = value - epoch
    milliseconds = (delta.days * 86400 + delta.seconds) * 1000 + ceil(delta.microseconds / 1000)
    # PostgreSQL 的 UUID 按字节排序；钳制到 UUID 范围也支持 1970 年以前的查询。
    return UUID(int=max(0, min(milliseconds << 80, (1 << 128) - 1)))


def _filters(start_time=None, end_time=None, kb_id=None, config_id=None):
    clauses, values = [], []
    for value, clause in (
        (start_time, "q.id >= %s"), (end_time, "q.id < %s"),
        (kb_id, "q.session_id IN (SELECT id FROM session WHERE kb_id=%s)"),
        (config_id, "q.config_id=%s"),
    ):
        if value is not None:
            clauses.append(clause)
            values.append(_time_bound(value) if isinstance(value, datetime) else value)
    return clauses, values


@router.get("/qa_records")
def list_records(
    start_time: Annotated[AwareDatetime | None, Query()] = None,
    end_time: Annotated[AwareDatetime | None, Query()] = None,
    kb_id: UUID | None = None,
    refused: bool | None = None,
    degraded: Degradation | None = None,
    config_id: ConfigID | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    conn=Depends(connection),
):
    """按 UUIDv7 创建时间倒序分页，时间范围为 [start_time, end_time)。

    时间必须带时区，返回的 created_at 为 UTC、精度为毫秒。所有过滤取交集；
    degraded 匹配数组中的具体值。知识库通过 session 归属判定，session_id 为空的
    记录仍在无知识库过滤时返回。保留现有 UUID 和 cfg_哈希格式，不添加展示前缀。
    total 是过滤后、分页前的记录数；空页仍返回 total。读取使用同一数据库快照。
    """
    if start_time is not None and end_time is not None and start_time >= end_time:
        raise HTTPException(422, "start_time must be before end_time")
    clauses, values = _filters(start_time, end_time, kb_id, config_id)
    if refused is not None:
        clauses.append("q.refused=%s")
        values.append(refused)
    if degraded is not None:
        clauses.append("q.degraded ? %s")
        values.append(degraded)
    where = " AND ".join(clauses) or "TRUE"
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        total = conn.execute(f"SELECT count(*) AS n FROM qa_record q WHERE {where}", values).fetchone()["n"]
        items = conn.execute(
            f"SELECT q.*, {CREATED_AT} AS created_at FROM qa_record q WHERE {where} "
            "ORDER BY q.id DESC LIMIT %s OFFSET %s", [*values, limit, offset],
        ).fetchall()
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/stats")
def stats(
    window: Literal["24h", "7d"] = "24h",
    kb_id: UUID | None = None,
    config_id: ConfigID | None = None,
    conn=Depends(connection),
):
    """直接聚合 qa_record，不建统计表；窗口为请求时刻向前 24h/7d，左闭右开。

    时间来自 UUIDv7；各查询使用同一时间边界、同一数据库快照。分母为窗口内
    所有记录（包括失败、拒答、尚未完成的记录），不是消息数或成功回答数。
    refusal_rate 为 refused=true 的比例，degraded_rate 为 degraded 非空的比例；
    degraded_by_reason 按每题去重，分别除以总题数，多原因的比例相加可以超过 1。
    空窗口各计数/比率为 0，明细为空。可按知识库、配置进一步取交集。

    timings 为各阶段实际记录的非负数字毫秒样本，以 PostgreSQL percentile_cont
    线性插值得到 P50/P95；缺失/非法值不补零，count 为该阶段有效样本数。
    usage 保留上游实际提供的非负整数 token 计数器，不推算 total_tokens 或费用。
    embedding/rewrite/sufficiency 对应同名配置，rerank 对应 retrieval.rerank，
    llm 对应 generation；其他阶段尝试同名配置。按快照中的 (provider, model)
    合并，同模型多阶段相加；
    未知模型用 null 单独归组，不套用当前配置。totals 为计数器总量，per_question
    为总量除以窗口总题数（包含未调用该模型的题），reported_questions 为提供该
    计数器的题数。未报告用量不会伪造 token，空 usage 不产生模型行。
    """
    end_time = _now()
    start_time = end_time - (timedelta(hours=24) if window == "24h" else timedelta(days=7))
    clauses, values = _filters(start_time, end_time, kb_id, config_id)
    selected = "SELECT q.* FROM qa_record q WHERE " + " AND ".join(clauses)
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        counts = conn.execute(f"""WITH selected AS ({selected})
            SELECT count(*) AS question_count,
                count(*) FILTER (WHERE refused) AS refused_count,
                count(*) FILTER (WHERE degraded <> '[]'::jsonb) AS degraded_count
            FROM selected""", values).fetchone()
        n = counts["question_count"]
        reasons = conn.execute(f"""WITH selected AS ({selected})
            SELECT reason, count(DISTINCT q.id) AS count FROM selected q
            CROSS JOIN LATERAL jsonb_array_elements_text(q.degraded) AS d(reason)
            GROUP BY reason ORDER BY reason""", values).fetchall()
        timings = conn.execute(f"""WITH selected AS ({selected})
            SELECT t.key AS stage, count(*) AS count,
                percentile_cont(0.5) WITHIN GROUP (ORDER BY t.value::text::double precision) AS p50_ms,
                percentile_cont(0.95) WITHIN GROUP (ORDER BY t.value::text::double precision) AS p95_ms
            FROM selected q CROSS JOIN LATERAL jsonb_each(q.timings) t
            WHERE CASE WHEN jsonb_typeof(t.value)='number' THEN t.value::text::numeric >= 0 ELSE false END
            GROUP BY t.key ORDER BY t.key""", values).fetchall()
        tokens = conn.execute(f"""WITH selected AS ({selected}), counters AS (
            SELECT q.id,
                model_config.value ->> 'provider' AS provider,
                model_config.value ->> 'model' AS model,
                t.key AS counter, t.value::text::numeric AS tokens
            FROM selected q JOIN config c ON c.id=q.config_id
            CROSS JOIN LATERAL jsonb_each(q.usage) u
            CROSS JOIN LATERAL (SELECT CASE
                WHEN u.key='rerank' THEN c.content #> '{{retrieval,rerank}}'
                WHEN u.key='llm' THEN c.content -> 'generation'
                ELSE c.content -> u.key END AS value) model_config
            CROSS JOIN LATERAL jsonb_each(CASE WHEN jsonb_typeof(u.value)='object'
                THEN u.value ELSE '{{}}'::jsonb END) t
            WHERE jsonb_typeof(t.value)='number' AND t.value::text ~ '^[0-9]+$'
        ) SELECT provider, model, counter, sum(tokens) AS tokens,
            count(DISTINCT id) AS reported_questions FROM counters
            GROUP BY provider, model, counter ORDER BY provider, model, counter""", values).fetchall()
    usage = {}
    for row in tokens:
        key = (row["provider"], row["model"])
        entry = usage.setdefault(key, {"provider": key[0], "model": key[1], "totals": {},
                                       "per_question": {}, "reported_questions": {}})
        counter, total = row["counter"], int(row["tokens"])
        entry["totals"][counter] = total
        entry["per_question"][counter] = total / n if n else 0.0
        entry["reported_questions"][counter] = row["reported_questions"]
    return {
        "window": window, "start_time": start_time, "end_time": end_time, **counts,
        "refusal_rate": counts["refused_count"] / n if n else 0.0,
        "degraded_rate": counts["degraded_count"] / n if n else 0.0,
        "degraded_by_reason": {r["reason"]: {"count": r["count"], "rate": r["count"] / n} for r in reasons},
        "timings": {r["stage"]: {k: v for k, v in r.items() if k != "stage"} for r in timings},
        "usage": list(usage.values()),
    }
