"""Lint only what a pull request changes, and report problems as GitHub annotations.

Runs flake8, black and isort on the Python files the PR touches, then keeps only the findings on lines the
PR added or changed - older problems elsewhere in a file never fail a PR. Each kept finding is printed as a
GitHub Actions `::error` workflow command, which GitHub shows inline on the PR's "Files changed" tab.

    python scripts/ci/pr_lint.py --base-ref origin/main

Exit code 1 if any changed line has a problem.
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    col: int
    tool: str
    code: str
    message: str
    end_line: int | None = None

    def touches(self, changed: dict[str, set[int]]) -> bool:
        lines = changed.get(self.path, set())
        return any(n in lines for n in range(self.line, (self.end_line or self.line) + 1))

    def annotation(self) -> str:
        props = [f"file={self.path}", f"line={self.line}"]
        if self.end_line and self.end_line != self.line:
            props.append(f"endLine={self.end_line}")
        else:
            props.append(f"col={self.col}")
        props.append(f"title={f'{self.tool} {self.code}'.strip()}")
        return f"::error {','.join(props)}::{_escape(self.message)}"


def _escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


# --- parsing ------------------------------------------------------------------------------------------
def parse_changed_lines(diff: str) -> dict[str, set[int]]:
    """{path: line numbers added or changed in the new version} from `git diff --unified=0`."""
    changed: dict[str, set[int]] = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            path = None if target == "/dev/null" else target.removeprefix("b/")
        elif path and (m := HUNK.match(line)):
            start, count = int(m.group(3)), int(m.group(4) or 1)
            if count:
                changed.setdefault(path, set()).update(range(start, start + count))
    return changed


def parse_flake8(output: str) -> list[Finding]:
    findings = []
    for line in output.splitlines():
        parts = line.split(":", 4)
        if len(parts) == 5 and parts[1].isdigit():
            path, row, col, code, text = parts
            findings.append(Finding(path.replace("\\", "/"), int(row), int(col), "flake8", code, text.strip()))
    return findings


def parse_formatter_diff(diff: str, tool: str, root: Path | None = None) -> list[Finding]:
    """One finding per hunk of a black/isort --diff, spanning the current file's lines it would rewrite."""
    findings = []
    path = None
    for line in diff.splitlines():
        if line.startswith("--- "):
            path = _diff_path(line[4:], root)
        elif path and (m := HUNK.match(line)):
            start, count = int(m.group(1)), int(m.group(2) or 1)
            start = max(start, 1)
            end = start + max(count, 1) - 1
            message = f"Not formatted with {tool}. Run `{tool} {path}` to fix."
            findings.append(Finding(path, start, 1, tool, "", message, end_line=end))
    return findings


def _diff_path(header: str, root: Path | None) -> str:
    raw = header.split("\t")[0].strip()
    raw = re.sub(r":(before|after)$", "", raw)  # isort's header suffix
    path = Path(raw)
    if root is not None:
        try:
            path = path.relative_to(root)  # isort prints absolute paths; black prints them as given
        except ValueError:
            pass
    return path.as_posix()


# --- running ------------------------------------------------------------------------------------------
def _run(args: list[str], root: Path) -> str:
    return subprocess.run(args, cwd=root, capture_output=True, text=True, encoding="utf-8").stdout


def changed_python_lines(root: Path, base_ref: str) -> dict[str, set[int]]:
    # base...HEAD diffs against the merge base, so commits that landed on the base branch later don't count.
    diff = _run(
        ["git", "diff", "--unified=0", "--no-color", "--diff-filter=AMR", f"{base_ref}...HEAD", "--", "*.py"], root
    )
    return {path: lines for path, lines in parse_changed_lines(diff).items() if (root / path).is_file()}


def lint(files: list[str], root: Path) -> list[Finding]:
    python = sys.executable
    fmt = "%(path)s:%(row)d:%(col)d:%(code)s:%(text)s"
    findings = parse_flake8(_run([python, "-m", "flake8", f"--format={fmt}", *files], root))
    findings += parse_formatter_diff(
        _run([python, "-m", "black", "--check", "--diff", "-q", *files], root), "black", root
    )
    findings += parse_formatter_diff(
        _run([python, "-m", "isort", "--check-only", "--diff", *files], root), "isort", root
    )
    return findings


def write_summary(findings: list[Finding], checked: int) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    lines = [f"### Lint: {len(findings)} problem(s) on changed lines in {checked} file(s)\n"]
    if findings:
        lines += ["| File | Line | Tool | Code | Message |", "| --- | --- | --- | --- | --- |"]
        pipe = "\\|"  # escape | so a message can't break the Markdown table
        lines += [f"| {f.path} | {f.line} | {f.tool} | {f.code} | {f.message.replace('|', pipe)} |" for f in findings]
    with open(summary, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-ref", default="origin/main", help="branch the PR merges into")
    parser.add_argument("--root", default=".", help="repository root")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    changed = changed_python_lines(root, args.base_ref)
    if not changed:
        print("No Python changes to lint.")
        write_summary([], 0)
        return 0

    findings = lint(sorted(changed), root)
    relevant = [f for f in findings if f.touches(changed)]
    for finding in relevant:
        print(finding.annotation())
    older = len(findings) - len(relevant)
    print(f"{len(relevant)} problem(s) on changed lines in {len(changed)} file(s); {older} older one(s) ignored.")
    write_summary(relevant, len(changed))
    return 1 if relevant else 0


if __name__ == "__main__":
    sys.exit(main())
