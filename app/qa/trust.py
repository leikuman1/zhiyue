"""M5 充分性响应校验与固定拒答文案。"""
import json
import re


def validate_sufficiency(text, count):
    output = json.loads(text)
    if not isinstance(output, dict) or output.get("verdict") not in ("sufficient", "partial", "insufficient"):
        raise ValueError("Invalid sufficiency verdict")
    for key in ("covered", "missing"):
        if not isinstance(output.get(key), list) or any(not isinstance(v, str) or not v.strip() for v in output[key]):
            raise ValueError("Invalid sufficiency coverage")
    ids = output.get("supporting_cite_ids")
    if not isinstance(ids, list) or any(type(n) is not int or not 1 <= n <= count for n in ids):
        raise ValueError("Invalid sufficiency citations")
    if output["verdict"] == "partial" and (not output["covered"] or not output["missing"]):
        raise ValueError("Partial verdict requires covered and missing parts")
    if output["verdict"] == "sufficient" and output["missing"]:
        raise ValueError("Sufficient verdict cannot have missing parts")
    if output["verdict"] == "insufficient" and (output["covered"] or ids):
        raise ValueError("Insufficient verdict cannot claim supporting evidence")
    return {key: output[key] for key in ("verdict", "covered", "missing", "supporting_cite_ids")}


def is_chinese(question):
    if re.search(r"(?:answer|reply|respond)\s+in\s+English", question, re.I):
        return False
    if re.search(r"(?:用|使用|以)\s*(?:中文|汉语)|(?:answer|reply|respond)\s+in\s+Chinese", question, re.I):
        return True
    # Paper titles and quoted terms do not determine the surrounding question's language.
    prose = re.sub(r"《[^》]*》|[\"“][^\"”]*[\"”]", "", question)
    if re.match(r"\s*(?:what|which|who|where|when|why|how|does|do|is|are|can|could|please)\b", prose, re.I):
        return False
    return bool(re.search(r"[㐀-鿿]", prose))


def refusal_answer(question, reason, count, rows):
    chinese = is_chinese(question)
    if reason == "empty_scope":
        return "当前范围内还没有可用的论文" if chinese else "There are no available papers in the current scope."
    answer = (f"在当前范围（{count} 篇论文）中没有找到足以回答这个问题的内容。以下是最接近的几段，可能有参考价值："
              if chinese else
              f"No content sufficient to answer this question was found in the current scope ({count} papers). "
              "The following are the closest passages and may be useful as related material:")
    if not rows:
        return (f"在当前范围（{count} 篇论文）中没有找到足以回答这个问题的内容。"
                if chinese else f"No content sufficient to answer this question was found in the current scope ({count} papers).")
    for n, row in enumerate(rows, 1):
        section = row["section_path"]
        if isinstance(section, list):
            section = " > ".join(section)
        pages = f"{row['page_start']}-{row['page_end']}"
        answer += f"\n[{n}] 《{row['document_title'] or ''}》 {section} " + (f"第 {pages} 页" if chinese else f"pp. {pages}")
    return answer


def related_citations(rows):
    return [{"cite_id": n, "chunk_id": str(row["id"]), "version_id": str(row["version_id"]),
             "page_start": row["page_start"], "page_end": row["page_end"], "role": "related"}
            for n, row in enumerate(rows, 1)]
