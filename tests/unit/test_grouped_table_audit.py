from __future__ import annotations

import pytest

from tools.research_qa import audit_grouped_table_cells as audit


def _glyphs(extra=()):
    chars = []
    for i, y in enumerate(audit._BASELINES):
        for x in ([100, 160, 290, 415] if not i else [100, 160, 215, 245, 290, 328, 370, 415, 461, 494]):
            chars.append((ord("a"), 0, (x, y), (x - 1, y - 5, x + 1, y + 1)))
    for x, y, letter in extra:
        chars.append((ord(letter), 0, (x, y), (x - 1, y - 4, x + 1, y + 1)))
    return [{"chars": chars}]


def test_independent_glyph_controls_check_vertical_script_positions():
    cells = audit._printed(_glyphs([(249, 144.7, "b"), (165, 152.7, "−"), (169, 152.7, "9")]))
    assert cells[0][3] == "a/a_{b}"
    assert cells[1][1] == "a^{-9}"
    with pytest.raises(ValueError, match="baseline"):
        audit._printed(_glyphs([(165, 154, "7")]))


def _fixture():
    header = ["Time / Sample", *(f"{i} / metric" for i in range(9))]
    values = [[f"Row{i}", "< $10^{-6}$", *(str(i + j) for j in range(8))] for i in range(1, 40)]
    lines = [header, ["---"] * 10, *values]
    page = "\n".join("| " + " | ".join(row) + " |" for row in lines)
    rows = []
    for i, row in enumerate(values, 1):
        pairs = "; ".join(f"{k} = {v}" for k, v in zip(header[1:], row[1:]))
        meta = dict(table_caption="Table 5. Detailed significance test results", page_start=50, page_end=50,
                    table_headers=header, table_row_index=i, table_row_label=row[0])
        rows.append(dict(text=f"{header[0]}: {row[0]}. {pairs}", meta=meta))
    return page, [list(map(audit._normal, row)) for row in [header, *values]], rows


def test_check_fails_if_a_numeric_script_is_flattened_or_shifted_after_indexing():
    page, printed, rows = _fixture()
    assert audit._check(page, printed, rows)["values"] == 351
    with pytest.raises(ValueError, match="Markdown"):
        audit._check(page.replace("$10^{-6}$", "10−6", 1), printed, rows)
    rows[15]["text"] = rows[15]["text"].replace("10^{-6}", "10^{6}")
    with pytest.raises(ValueError, match="Indexed facts"):
        audit._check(page, printed, rows)
    with pytest.raises(ValueError, match="39 indexed"):
        audit._check(page, printed, rows[:-1])
