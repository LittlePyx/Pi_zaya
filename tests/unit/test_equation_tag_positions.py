"""Keep actual display labels distinct from prose, arguments and years."""
from __future__ import annotations

import pytest

from kb.converter.structured_indices import _build_equation_index_payload
from kb.equation_tags import matches_equation_tag, requested_equation_tags
from kb.source_blocks import build_source_blocks, extract_equation_number


@pytest.mark.parametrize("raw", [
    "Hildebrandt et al. (2020) still find a discrepancy.", "reported by Smith (1999)",
    "(2014), we obtain a range of 2.1", "in condition (3) the rate changes", "x = f(2)",
    "x = f (2) + g(4)", "0031 - 9007 = 20 = 125(10) = 101102", r"\log(2) = 0.69",
    "The variance of Y is reported in the article (7)", "The area was x = 0.6 (2012)",
    "Theorem (2)", "Algorithm (8)", r"x = g(2) \tag{8b}", r"\tau = h(1) \tag{A.4}",
])
def test_internal_parentheses_are_not_numeric_identifiers(raw):
    assert not extract_equation_number(raw)
    assert not extract_equation_number("$$\n" + raw + "\n$$")


@pytest.mark.parametrize("value,number", [
    ("Explain Eq. (3) given the two observations", 3), ("Which quantity does Equation 12 describe?", 12),
    ("公式（41）的含义是什么？", 41), (r"$$ u = 3x \tag{25} $$", 25),
    (r"$$ y(x) = f(22) + 3 \quad (27) $$", 27), ("$$\nx = a + b\n(4)\n$$", 4),
    ("y = x + 1 (12)", 12), (r"\tag{2019}", 2019), ("(6)", 6),
])
def test_explicit_and_trailing_identifiers(value, number):
    assert extract_equation_number(value) == number


@pytest.mark.parametrize("label", ["12a", "A.7"])
def test_compound_tex_labels_are_searchable_without_an_invented_integer(tmp_path, label):
    md = "<!-- kb_page: 9 -->\n\n$$\ny = g(13) " + "\\tag{" + label + "}\n$$"
    blocks = build_source_blocks(md, doc_id="paper")
    block, = [b for b in blocks if b["kind"] == "equation"]
    assert not block.get("number") and block["equation_tag"] == label
    assert matches_equation_tag(block, md, {label.casefold()})
    assert matches_equation_tag({"kind": "equation"}, md, {label.casefold()})
    assert not matches_equation_tag(block, md, {"13"})
    entry, = _build_equation_index_payload(tmp_path/"paper.md", blocks, md)["equations"]
    assert entry["equation_tag"] == label and entry["equation_number"] == 0


def test_chinese_shorthand_requires_parentheses_and_avoids_unrelated_words():
    assert requested_equation_tags("请核对式（14a）和式 (14b) 的结果。") == {"14a", "14b"}
    assert requested_equation_tags("式（4）的参数") == {"4"}
    for word in ("格式", "制式", "模式", "样式", "方式", "仪式", "形式"):
        assert not requested_equation_tags(word + "（4）")
    assert not requested_equation_tags("式4")
    assert requested_equation_tags("Eqn. (6) versus Eq. (3a)") == {"6", "3a"}
