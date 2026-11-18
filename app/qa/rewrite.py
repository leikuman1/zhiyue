"""M4 bounded history and validated retrieval-only question rewriting."""
import json
import re

from app.ingest.structured import estimate_tokens


def truncate_tokens(text, budget):
    # Same versioned CJK/other approximation as context construction.
    low, high = 0, min(len(text), budget * 4)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def load_history(conn, session_id, before_id, config):
    max_turns = config["max_turns"]
    document_turns = config.get("recent_document_turns", 4)
    rows = conn.execute("""SELECT q.question_raw,q.answer AS content,q.citations
        FROM qa_record q JOIN message m ON m.id=q.message_id
        WHERE q.session_id=%s AND m.id<%s ORDER BY m.id DESC LIMIT %s""",
        (session_id, before_id, max(max_turns, document_turns))).fetchall()
    # Use each record's own question/answer pair: concurrent requests can
    # interleave message IDs, so adjacent user/assistant messages need not match.
    # In-flight answers remain NULL and must never become historical evidence.
    turns = [({"content": row["question_raw"]}, row) for row in rows if row["content"] is not None]
    history, used = [], 0
    for user, answer in turns[:max_turns]:
        content = truncate_tokens(re.sub(r"\[[0-9]+\]", "", answer["content"]),
                                  config.get("assistant_max_tokens", 300))
        turn = [{"role": "user", "content": user["content"]},
                {"role": "assistant", "content": content}]
        cost = sum(estimate_tokens(m["content"]) for m in turn)
        if used + cost > config["token_budget"]:
            break
        history[0:0] = turn
        used += cost

    # Document numbering is independent of the history token budget. Resolve
    # stored version IDs, so older-version citations still identify the paper.
    citations = [cite for _, answer in reversed(turns[:document_turns])
                 for cite in answer["citations"]]
    versions = list({cite["version_id"] for cite in citations})
    documents = conn.execute("""SELECT v.id,d.id AS document_id,d.title FROM document_version v
        JOIN document d ON d.id=v.document_id WHERE v.id=ANY(%s::uuid[])""", (versions,)).fetchall() if versions else []
    by_version = {str(d["id"]): d for d in documents}
    recent, seen = [], set()
    for cite in citations:
        document = by_version.get(cite["version_id"])
        if document and document["document_id"] not in seen:
            recent.append({"document_id": str(document["document_id"]), "title": document["title"] or ""})
            seen.add(document["document_id"])
    return bool(rows), history, recent


def rewrite_messages(prompt, question, history, documents):
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps({"history": history,
             "recent_documents": documents, "question": question}, ensure_ascii=False)}]


def validate_rewrite(text, question, documents):
    output = json.loads(text)
    if not isinstance(output, dict):
        raise ValueError("Invalid rewrite object")
    standalone = output.get("standalone_question")
    ids = output.get("referenced_document_ids")
    if (not isinstance(standalone, str) or not standalone.strip()
            or len(standalone) > 3 * len(question) + 200
            or not isinstance(ids, list) or type(output.get("changed")) is not bool):
        raise ValueError("Invalid rewrite fields")
    allowed = {d["document_id"] for d in documents}
    if any(not isinstance(doc_id, str) or doc_id not in allowed for doc_id in ids):
        raise ValueError("Unknown rewrite document")
    # Log the actual textual change rather than trusting inconsistent metadata.
    return standalone, list(dict.fromkeys(ids)), standalone != question


def narrow_scope(default, document_ids):
    if not document_ids:
        return dict(default)
    allowed = default["document_ids"]
    ids = [doc_id for doc_id in document_ids if not allowed or doc_id in allowed]
    # [] conventionally means the entire KB. Preserve an explicit empty
    # intersection instead of accidentally widening the scope to every paper.
    return {"document_ids": ids} if ids else {"document_ids": [], "empty": True}
