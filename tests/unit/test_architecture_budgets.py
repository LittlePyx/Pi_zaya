from __future__ import annotations

import subprocess

from tools import check_architecture_budgets as budgets


def test_strict_mode_catches_growth_below_the_static_ceiling(tmp_path, monkeypatch, capsys):
    source = tmp_path / "protected.py"
    source.write_text("one\ntwo\nthree\n", encoding="utf-8")
    monkeypatch.setattr(budgets, "ROOT", tmp_path)
    monkeypatch.setattr(budgets, "LINE_BUDGETS", {"protected.py": 4})
    monkeypatch.setattr(budgets, "_git", lambda *args: "abc123" if args[0] == "rev-parse" else "one\ntwo\n")
    assert budgets.main([]) == 0
    assert budgets.main(["--base-ref", "before"]) == 1
    assert "3 lines exceeds 2 at before" in capsys.readouterr().out
    source.write_text("shorter", encoding="utf-8")
    assert budgets.main(["--base-ref", "before"]) == 0
    source.write_text("a\n" * 5, encoding="utf-8")
    assert budgets.main(["--base-ref", "before"]) == 1
    assert "frozen budget 4" in capsys.readouterr().out


def test_unavailable_comparison_does_not_silently_skip_the_git_check(monkeypatch):
    def missing(*args):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(budgets, "_git", missing)
    assert budgets.main(["--base-ref", "unavailable"]) == 1
