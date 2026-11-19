"""Small M5 language-policy regressions independent of models and PostgreSQL."""
import pytest

from app.qa.trust import is_chinese


@pytest.mark.parametrize("question,expected", [
    ("这篇论文使用了哪些训练数据？Please answer in English.", False),
    ("What does 《中文论文标题》 report? Please answer in English.", False),
    ("这篇 Transformer 论文的 training dataset 是什么？", True),
    ("论文中的 Rerank 和 Embedding 有什么不同？", True),
])
def test_explicit_english_request_overrides_chinese_while_technical_terms_do_not(question, expected):
    assert is_chinese(question) is expected
