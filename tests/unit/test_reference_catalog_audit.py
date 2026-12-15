"""The additional whole-entry check must leave the original edge metric intact."""
from __future__ import annotations

import json
import sys

from tools.research_qa import audit_reference_catalogs as audit


def test_a_catalog_can_match_both_ends_and_still_omit_an_interior_field():
    first, last = "a" * 16, "z" * 16
    body = f"{first} with the instrument {last}"
    pages = [audit._fold(f"{first} with a different instrument {last}")]
    section = {"refs": [{"reference_number": 4, "synthetic_reference_number": True,
                         "reference_text": body, "page_start": 1, "page_end": 1}]}
    result = audit._measure(section, pages, pages, (1, [1], first, last))
    assert result["structure_ok"] and not result["edge_misses"]
    assert result["whole_misses"] == [4]


def test_a_cross_page_entry_must_use_both_ends_of_the_declared_range():
    check = audit._whole_entry_present
    assert check("abcdef", ["abcdefabc", "def"], 1, 2)
    assert check("abcdef", ["abc", "de", "f"], 1, 3)
    assert not check("abcdef", ["abcdef", "other"], 1, 2)
    assert not check("abcdef", ["other", "abcdef"], 1, 2)
    assert not check("abcdef", ["abc", "", "def"], 1, 3)
    assert not check("abcdef", ["abc", "headerdef"], 1, 2)
    assert not check("abcdef", ["abc", "abcdef", "def"], 1, 3)


def test_empty_text_and_invalid_page_ranges_cannot_verify_an_entry():
    check = audit._whole_entry_present
    assert not check("", ["abc"], 1, 1)
    assert not check("abc", ["abc"], 0, 1)
    assert not check("abc", ["abc"], 1, 2)
    assert not check("abc", ["abc", "abc"], 2, 1)
    assert check("abc", ["def", "abc"], 2, 2)


def test_stricter_command_reports_the_same_counts_before_failing(monkeypatch, capsys):
    args = ["audit", "--pdf-dir", ".", "--converted-dir", "."]
    row = {"structure_ok": True, "unresolved": 0, "edge_misses": 0, "whole_misses": 1}
    monkeypatch.setattr(audit, "audit", lambda *_: row)
    monkeypatch.setattr(sys, "argv", args)
    assert audit.main() == 0
    assert json.loads(capsys.readouterr().out) == row
    monkeypatch.setattr(sys, "argv", [*args, "--require-contiguous"])
    assert audit.main() == 1
    assert json.loads(capsys.readouterr().out) == row
    row["whole_misses"] = 0
    assert audit.main() == 0
    row["unresolved"] = 1
    assert audit.main() == 1
