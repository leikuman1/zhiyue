CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE config (
    id text PRIMARY KEY CHECK (id ~ '^cfg_[0-9a-f]{64}$'),
    content jsonb NOT NULL,
    prompts jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE FUNCTION immutable_config() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'config snapshots are immutable';
END;
$$;
CREATE TRIGGER config_immutable BEFORE UPDATE OR DELETE ON config
FOR EACH ROW EXECUTE FUNCTION immutable_config();

CREATE TABLE knowledge_base (
    id uuid PRIMARY KEY,
    name text NOT NULL,
    description text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE document (
    id uuid PRIMARY KEY,
    kb_id uuid NOT NULL REFERENCES knowledge_base(id),
    title text,
    current_version_id uuid,
    status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','deleted')),
    created_at timestamptz NOT NULL DEFAULT now(),
    deleted_at timestamptz,
    UNIQUE(id, kb_id)
);
CREATE TABLE document_version (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL,
    kb_id uuid NOT NULL,
    is_active boolean NOT NULL DEFAULT true,
    file_path text NOT NULL,
    file_hash text NOT NULL CHECK (file_hash ~ '^[0-9a-f]{64}$'),
    page_count integer CHECK (page_count > 0),
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','processing','ready','failed','low_quality')),
    parse_report jsonb NOT NULL DEFAULT '{}',
    config_id text NOT NULL REFERENCES config(id),
    error text,
    FOREIGN KEY(document_id, kb_id) REFERENCES document(id, kb_id),
    UNIQUE(id, document_id),
    UNIQUE(id, kb_id, document_id)
);
CREATE UNIQUE INDEX version_dedup ON document_version(kb_id, file_hash, config_id) WHERE is_active;
ALTER TABLE document ADD CONSTRAINT document_current_version_fk
    FOREIGN KEY(current_version_id, id) REFERENCES document_version(id, document_id);

-- Serialize activation and version status changes on the same knowledge base.
-- This protects the ready/current invariant and concurrent model activation.
CREATE FUNCTION guard_document() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE v_status text; v_model text;
BEGIN
    IF TG_OP = 'UPDATE' AND NEW.kb_id IS DISTINCT FROM OLD.kb_id THEN
        RAISE EXCEPTION 'moving documents between knowledge bases is unsupported';
    END IF;
    PERFORM 1 FROM knowledge_base WHERE id = NEW.kb_id FOR UPDATE;
    IF NEW.current_version_id IS NOT NULL THEN
        IF NEW.status <> 'active' THEN RAISE EXCEPTION 'deleted document cannot have a current version'; END IF;
        SELECT v.status, c.content #>> '{embedding,model}' INTO v_status, v_model
        FROM document_version v JOIN config c ON c.id=v.config_id
        WHERE v.id=NEW.current_version_id AND v.document_id=NEW.id;
        IF v_status IS DISTINCT FROM 'ready' THEN RAISE EXCEPTION 'current version must be ready and owned by document'; END IF;
        IF EXISTS (
            SELECT 1 FROM document d JOIN document_version v ON v.id=d.current_version_id
            JOIN config c ON c.id=v.config_id
            WHERE d.kb_id=NEW.kb_id AND d.id<>NEW.id AND d.status='active'
              AND (c.content #>> '{embedding,model}') IS DISTINCT FROM v_model
        ) THEN RAISE EXCEPTION 'embedding model mismatch'; END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER document_guard BEFORE INSERT OR UPDATE ON document
FOR EACH ROW EXECUTE FUNCTION guard_document();
CREATE FUNCTION sync_version_active() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.status IS DISTINCT FROM OLD.status THEN
        UPDATE document_version SET is_active=(NEW.status='active') WHERE document_id=NEW.id;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER document_active AFTER UPDATE OF status ON document
FOR EACH ROW EXECUTE FUNCTION sync_version_active();
CREATE FUNCTION guard_version() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE d_status text;
BEGIN
    PERFORM 1 FROM knowledge_base WHERE id=NEW.kb_id FOR UPDATE;
    SELECT status INTO d_status FROM document WHERE id=NEW.document_id AND kb_id=NEW.kb_id;
    NEW.is_active := (d_status='active');
    IF TG_OP = 'UPDATE' THEN
        IF (NEW.document_id, NEW.kb_id, NEW.config_id, NEW.file_hash) IS DISTINCT FROM
           (OLD.document_id, OLD.kb_id, OLD.config_id, OLD.file_hash) THEN
            RAISE EXCEPTION 'version identity is immutable';
        END IF;
        IF NEW.status <> 'ready' AND EXISTS (SELECT 1 FROM document WHERE current_version_id=OLD.id) THEN
            RAISE EXCEPTION 'current version must remain ready';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER version_guard BEFORE INSERT OR UPDATE ON document_version
FOR EACH ROW EXECUTE FUNCTION guard_version();

CREATE TABLE chunk (
    id uuid PRIMARY KEY,
    version_id uuid NOT NULL,
    kb_id uuid NOT NULL,
    document_id uuid NOT NULL,
    seq integer NOT NULL CHECK (seq >= 0),
    section_path text NOT NULL DEFAULT '',
    page_start integer NOT NULL CHECK (page_start >= 1),
    page_end integer NOT NULL CHECK (page_end >= page_start),
    text text NOT NULL,
    text_hash text NOT NULL CHECK (text_hash ~ '^[0-9a-f]{64}$'),
    token_count integer NOT NULL CHECK (token_count >= 0),
    embedding vector(__EMBEDDING_DIM__) NOT NULL,
    embedding_model text NOT NULL,
    FOREIGN KEY(version_id, kb_id, document_id) REFERENCES document_version(id, kb_id, document_id),
    UNIQUE(version_id, seq)
);
CREATE INDEX chunk_embedding_hnsw ON chunk USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunk_scope ON chunk(kb_id, document_id);

CREATE TABLE session (
    id uuid PRIMARY KEY,
    kb_id uuid NOT NULL REFERENCES knowledge_base(id),
    scope jsonb NOT NULL DEFAULT '{}'
);
CREATE TABLE message (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES session(id),
    role text NOT NULL CHECK (role IN ('user','assistant')),
    content text NOT NULL,
    citations jsonb NOT NULL DEFAULT '[]',
    qa_record_id uuid
);
CREATE TABLE qa_record (
    id uuid PRIMARY KEY,
    request_id text NOT NULL,
    session_id uuid REFERENCES session(id),
    message_id uuid REFERENCES message(id),
    config_id text NOT NULL REFERENCES config(id),
    scope jsonb NOT NULL DEFAULT '{}',
    question_raw text NOT NULL,
    question_rewritten text,
    retrieved jsonb NOT NULL DEFAULT '[]',
    reranked jsonb NOT NULL DEFAULT '[]',
    context_chunk_ids uuid[] NOT NULL DEFAULT '{}',
    agent_trace jsonb,
    answer text,
    citations jsonb NOT NULL DEFAULT '[]',
    refused boolean NOT NULL DEFAULT false,
    refuse_reason text CHECK (refuse_reason IN ('empty_scope','low_retrieval_score','insufficient_evidence')),
    sufficiency jsonb,
    degraded jsonb NOT NULL DEFAULT '[]' CHECK (
        jsonb_typeof(degraded)='array' AND degraded <@ '["rerank_failed","invalid_citation_removed","no_citation","generation_failed","rewrite_failed","sufficiency_failed","plan_failed","cross_paper_citation_removed"]'::jsonb
    ),
    timings jsonb NOT NULL DEFAULT '{}',
    usage jsonb NOT NULL DEFAULT '{}',
    error text
);
ALTER TABLE message ADD FOREIGN KEY(qa_record_id) REFERENCES qa_record(id);
CREATE INDEX qa_request ON qa_record(request_id);
CREATE TABLE ingest_batch (
    id uuid PRIMARY KEY,
    kb_id uuid NOT NULL REFERENCES knowledge_base(id),
    config_id text NOT NULL REFERENCES config(id),
    total integer NOT NULL DEFAULT 0 CHECK (total>=0),
    accepted integer NOT NULL DEFAULT 0 CHECK (accepted>=0),
    deduplicated integer NOT NULL DEFAULT 0 CHECK (deduplicated>=0),
    rejected integer NOT NULL DEFAULT 0 CHECK (rejected>=0),
    items jsonb NOT NULL DEFAULT '[]',
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE task (
    id uuid PRIMARY KEY,
    type text NOT NULL DEFAULT 'ingest' CHECK (type='ingest'),
    target_id uuid NOT NULL REFERENCES document_version(id),
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','running','succeeded','failed')),
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts>=0),
    max_attempts integer NOT NULL DEFAULT 3 CHECK (max_attempts>0),
    locked_by text,
    locked_at timestamptz,
    last_error text,
    next_run_at timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    step_timings jsonb NOT NULL DEFAULT '{}',
    batch_id uuid REFERENCES ingest_batch(id)
);
CREATE INDEX task_pending ON task(next_run_at) WHERE status='pending';
CREATE INDEX task_batch ON task(batch_id);
CREATE TABLE eval_case (
    id text PRIMARY KEY CHECK (id LIKE 'case\_%' ESCAPE '\'),
    type text NOT NULL CHECK (type IN ('fact','locate','multi_turn','compare','unanswerable')),
    turns jsonb NOT NULL DEFAULT '[]',
    question text NOT NULL,
    scope_document_ids uuid[] NOT NULL DEFAULT '{}',
    answerable boolean NOT NULL,
    gold_evidence jsonb NOT NULL DEFAULT '[]',
    key_points jsonb NOT NULL DEFAULT '[]',
    compare_matrix jsonb,
    notes text
);
CREATE TABLE eval_run (
    id uuid PRIMARY KEY,
    config_id text NOT NULL REFERENCES config(id),
    git_commit text NOT NULL,
    cases_hash text NOT NULL CHECK (cases_hash ~ '^[0-9a-f]{64}$'),
    judge_config jsonb NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    results jsonb NOT NULL DEFAULT '[]',
    summary jsonb NOT NULL DEFAULT '{}'
);
