"""M4 malformed model boundaries and bounded-history edge cases."""
import json
from dataclasses import replace

import pytest
import yaml

from app.core.config import load_config
from app.core.settings import ROOT, Settings
from app.ingest.structured import estimate_tokens
from app.qa.rewrite import load_history, truncate_tokens, validate_rewrite
from app.core.ids import new_id
from app.providers.types import LLMResult
from app.qa.service import Question
from test_ingest_api import api


@pytest.mark.parametrize("output", [None, [], "text", 0, {},
    {"standalone_question": "ok", "referenced_document_ids": "id", "changed": False},
    {"standalone_question": "ok", "referenced_document_ids": [{}], "changed": False},
    {"standalone_question": "ok", "referenced_document_ids": [], "changed": 0},
    {"standalone_question": 10, "referenced_document_ids": [], "changed": True},
])
def test_invalid_output_shapes_degrade(output):
    with pytest.raises(ValueError):
        validate_rewrite(json.dumps(output), "question", [])


def test_maximum_length_boundary_and_actual_changed_flag():
    question = "question"
    limit = 3 * len(question) + 200
    output = {"standalone_question": "x" * limit, "referenced_document_ids": ["doc", "doc"], "changed": False}
    assert validate_rewrite(json.dumps(output), question, [{"document_id": "doc"}]) == ("x" * limit, ["doc"], True)
    output["standalone_question"] += "x"
    with pytest.raises(ValueError):
        validate_rewrite(json.dumps(output), question, [{"document_id": "doc"}])


@pytest.mark.parametrize("text", ["中英文 mixed " * 30, "😀" * 100, "x" * 1000, ""])
def test_truncation_retains_maximum_prefix_in_budget(text):
    truncated = truncate_tokens(text, 30)
    assert text.startswith(truncated) and estimate_tokens(truncated) <= 30
    if len(truncated) < len(text):
        assert estimate_tokens(text[:len(truncated) + 1]) > 30


def test_oversized_latest_turn_stops_history_but_retains_recent_documents():
    class Connection:
        def execute(self, query, params):
            self.rows = ([{"id": "ver", "document_id": "doc", "title": "Paper"}]
                         if "document_version" in query else [
                             {"question_raw": "long " * 2000, "content": "answer [1]", "citations": [{"version_id": "ver"}]}])
            return self

        def fetchall(self):
            return self.rows

    exists, history, documents = load_history(Connection(), "session", "before", {"max_turns": 4, "token_budget": 1000})
    assert exists and history == []
    assert documents == [{"document_id": "doc", "title": "Paper"}]


@pytest.mark.parametrize("section,key,value", [
    ("rewrite", "model", "other-model"), ("rewrite", "max_output_tokens", 100),
    ("history", "max_turns", 3), ("history", "token_budget", 900),
    ("history", "assistant_max_tokens", 200), ("history", "recent_document_turns", 3),
    ("history", "count_strategy", "other-v1"),
])
def test_m4_business_parameters_participate_in_config_hash(tmp_path, section, key, value):
    first = load_config(ROOT / "configs/default.yaml")
    first.content[section][key] = value
    path = tmp_path / "m4.yaml"
    path.write_text(yaml.safe_dump(first.content), encoding="utf-8")
    assert load_config(path).id != first.id


def test_rewrite_model_resolves_independently_and_prompt_participates_in_hash(tmp_path):
    settings = Settings.from_env()
    original = load_config(ROOT / "configs/default.yaml", settings=settings)
    changed = load_config(ROOT / "configs/default.yaml", settings=replace(settings, rewrite_model="independent-rewrite-model"))
    assert original.id != changed.id
    assert original.content["generation"] == changed.content["generation"]
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for role, name in original.content["prompts"].items():
        (prompts / f"{name}.txt").write_text(original.prompts[role] + ("\nExtra rule." if role == "rewrite" else ""), encoding="utf-8")
    assert load_config(ROOT / "configs/default.yaml", prompts_dir=prompts, settings=settings).id != original.id


def test_interleaved_concurrent_messages_keep_record_pairs(api, monkeypatch):
    from app.api import ingest
    client, kb, _, connect, app = api
    sid = client.post(f"/kbs/{kb}/sessions", json={}).json()["id"]
    snapshot = ingest.config_named(None, app.dependency_overrides[ingest.settings]())
    with connect() as conn:
        session = conn.execute("SELECT * FROM session WHERE id=%s", (sid,)).fetchone()
        # IDs allocated in the order A_user, B_user, A_assistant, B_assistant.
        # Old adjacency pairing yielded B_question + A_answer and lost a turn.
        ids = [new_id() for _ in range(6)]
        allocated = iter([ids[0], ids[2], ids[4], ids[1], ids[3], ids[5]])
        with monkeypatch.context() as patch:
            patch.setattr("app.qa.service.new_id", lambda: next(allocated))
            a = Question(conn, session, "Question A", session["scope"], snapshot, "a", None)
            b = Question(conn, session, "Question B", session["scope"], snapshot, "b", None)
        a.answer, b.answer = "Answer A", "Answer B"
        a.save()
        b.save()
        pending = Question(conn, session, "Still running", session["scope"], snapshot, "pending", None)
        _, history, _ = load_history(conn, sid, new_id(), snapshot.content["history"])
        assert history == [{"role": "user", "content": "Question A"},
                           {"role": "assistant", "content": "Answer A"},
                           {"role": "user", "content": "Question B"},
                           {"role": "assistant", "content": "Answer B"}]
        # Pending question still exists but its NULL answer never enters history.
        assert pending.question not in str(history)


def test_document_order_only_is_not_logged_as_scope_narrowing(monkeypatch, caplog):
    import logging
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Connection:
        def execute(self, *args):
            pass

    class Model:
        def complete(self, *args, **kwargs):
            return LLMResult(json.dumps({"standalone_question": "q", "changed": False,
                "referenced_document_ids": ["B", "A"]}), "model")

    documents = [{"document_id": "A"}, {"document_id": "B"}]
    monkeypatch.setattr("app.qa.service.load_history", lambda *args: (True, [], documents))
    scope = {"document_ids": ["A", "B"]}
    q = Question.__new__(Question)
    q.conn, q.session, q.scope = Connection(), {"id": "s", "scope": scope}, scope
    q.user_id, q.id, q.question, q.question_rewritten = "u", "q", "q", "q"
    q.explicit_scope, q.request_id = False, "scope-order"
    q.timings, q.usage, q.degraded = {}, {}, []
    q.snapshot = SimpleNamespace(id="cfg", prompts={"rewrite": "p"}, content={
        "history": {}, "rewrite": {"temperature": 0, "max_output_tokens": 200}})
    q.providers = SimpleNamespace(llm=lambda _: nullcontext(Model()))
    with caplog.at_level(logging.INFO, logger="zhiyue.qa"):
        q.rewrite()
    event = next(r for r in caplog.records if r.message == "qa_rewrite_finished")
    assert event.scope_narrowed is False and not q.degraded
