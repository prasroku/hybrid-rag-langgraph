"""PR lint policy: only lines a PR adds or changes can fail the check."""

from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.ci import pr_lint
from scripts.ci.pr_lint import Finding

CLEAN = "import os\n\n\ndef ok() -> str:\n    return os.getcwd()\n"


def test_parse_changed_lines_when_diff_has_hunks_returns_added_line_numbers() -> None:
    diff = (
        "diff --git a/app.py b/app.py\n"
        "+++ b/app.py\n"
        "@@ -3,0 +4,2 @@ def f():\n"
        "+x = 1\n"
        "+y = 2\n"
        "@@ -10 +12 @@\n"
        "+z = 3\n"
        "+++ b/scripts/new.py\n"
        "@@ -0,0 +1,3 @@\n"
        "@@ -5,2 +7,0 @@\n"
    )

    assert pr_lint.parse_changed_lines(diff) == {"app.py": {4, 5, 12}, "scripts/new.py": {1, 2, 3}}


def test_parse_flake8_when_output_given_returns_findings() -> None:
    out = "app.py:3:1:F401:'os' imported but unused\nsub/b.py:10:80:E711:comparison to None\n"

    assert pr_lint.parse_flake8(out) == [
        Finding("app.py", 3, 1, "flake8", "F401", "'os' imported but unused"),
        Finding("sub/b.py", 10, 80, "flake8", "E711", "comparison to None"),
    ]


def test_parse_formatter_diff_when_hunks_given_returns_one_finding_per_hunk() -> None:
    diff = "--- app.py\t2026-01-01\n+++ app.py\t2026-01-01\n@@ -2,3 +2,2 @@\n-a\n@@ -9 +8 @@\n-b\n"

    findings = pr_lint.parse_formatter_diff(diff, tool="black")

    assert [(f.path, f.line, f.end_line, f.tool) for f in findings] == [
        ("app.py", 2, 4, "black"),
        ("app.py", 9, 9, "black"),
    ]


def test_parse_formatter_diff_when_isort_header_has_suffix_strips_it() -> None:
    diff = "--- /tmp/repo/app.py:before\t2026\n+++ /tmp/repo/app.py:after\t2026\n@@ -1,2 +1,2 @@\n"

    (finding,) = pr_lint.parse_formatter_diff(diff, tool="isort", root=Path("/tmp/repo"))

    assert finding.path == "app.py"


@pytest.mark.parametrize(
    ("finding", "changed", "expected"),
    [
        (Finding("a.py", 4, 1, "flake8", "E1", "m"), {"a.py": {4}}, True),
        (Finding("a.py", 5, 1, "flake8", "E1", "m"), {"a.py": {4}}, False),
        (Finding("b.py", 4, 1, "flake8", "E1", "m"), {"a.py": {4}}, False),
        (Finding("a.py", 2, 1, "black", "", "m", end_line=6), {"a.py": {4}}, True),
        (Finding("a.py", 2, 1, "black", "", "m", end_line=3), {"a.py": {4}}, False),
    ],
    ids=["on-changed-line", "other-line", "other-file", "hunk-overlaps", "hunk-before"],
)
def test_touches_changes_when_finding_checked_matches_only_changed_lines(
    finding: Finding, changed: dict, expected: bool
) -> None:
    assert finding.touches(changed) is expected


@pytest.mark.parametrize(
    ("message", "escaped"),
    [("50% done", "50%25 done"), ("line1\nline2", "line1%0Aline2"), ("a\r\nb", "a%0D%0Ab")],
)
def test_annotation_when_message_has_special_chars_escapes_them(message: str, escaped: str) -> None:
    line = Finding("a.py", 3, 7, "flake8", "E1", message).annotation()

    assert line == f"::error file=a.py,line=3,col=7,title=flake8 E1::{escaped}"


def test_annotation_when_formatter_hunk_spans_lines_includes_end_line() -> None:
    line = Finding("a.py", 2, 1, "black", "", "Would reformat", end_line=4).annotation()

    assert line == "::error file=a.py,line=2,endLine=4,title=black::Would reformat"


def test_main_when_pr_adds_violations_reports_only_new_lines(git_repo: Callable, capsys) -> None:
    legacy = "import sys\n" + CLEAN  # F401 on line 1 predates the PR
    repo = git_repo(base={"app.py": legacy}, pr={"app.py": legacy + "x=1\n"})

    code = pr_lint.main(["--base-ref", "main", "--root", str(repo)])

    out = capsys.readouterr().out
    assert code == 1
    assert "line=7" in out and "E225" in out
    assert "F401" not in out
    assert "title=black" in out


def test_main_when_pr_is_clean_passes(git_repo: Callable, capsys) -> None:
    legacy = "import sys\n" + CLEAN
    repo = git_repo(base={"app.py": legacy}, pr={"app.py": legacy, "new.py": CLEAN})

    assert pr_lint.main(["--base-ref", "main", "--root", str(repo)]) == 0
    assert "::error" not in capsys.readouterr().out


def test_main_when_import_order_wrong_reports_isort(git_repo: Callable, capsys) -> None:
    repo = git_repo(base={"a.py": CLEAN}, pr={"b.py": "import sys\nimport os\n\nprint(os, sys)\n"})

    assert pr_lint.main(["--base-ref", "main", "--root", str(repo)]) == 1
    assert "title=isort" in capsys.readouterr().out


def test_main_when_no_python_changed_passes_without_running_linters(git_repo: Callable, capsys) -> None:
    repo = git_repo(base={"a.py": CLEAN}, pr={"README.md": "docs\n"})

    assert pr_lint.main(["--base-ref", "main", "--root", str(repo)]) == 0
    assert "No Python changes" in capsys.readouterr().out


def test_main_when_summary_path_set_writes_markdown_table(git_repo: Callable, tmp_path: Path, monkeypatch) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    repo = git_repo(base={"a.py": CLEAN}, pr={"a.py": CLEAN + "y=2\n"})

    pr_lint.main(["--base-ref", "main", "--root", str(repo)])

    text = summary.read_text(encoding="utf-8")
    assert "| a.py | 6 | flake8 | E225 |" in text
