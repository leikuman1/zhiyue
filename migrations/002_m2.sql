-- 已有非空标题保守视为手填，避免 M2 回填覆盖历史用户数据。
ALTER TABLE document ADD COLUMN title_source text
    CHECK (title_source IN ('manual', 'parsed'));
UPDATE document SET title_source='manual' WHERE title IS NOT NULL;
