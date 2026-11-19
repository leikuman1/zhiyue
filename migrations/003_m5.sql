-- M0 已预留 sufficiency JSONB、固定 refuse_reason 约束及 sufficiency_failed。
-- 历史问答及未执行 Rerank 的轮次允许为空；分数尺度由 Rerank 模型决定。
ALTER TABLE qa_record
    ADD COLUMN rerank_max_score double precision,
    ADD COLUMN rerank_score_threshold double precision;
