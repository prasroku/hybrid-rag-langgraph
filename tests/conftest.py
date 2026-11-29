import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def git_repo(tmp_path: Path) -> Callable[..., Path]:
    """A throwaway repo with the project's lint config: base commit on `main`, then a `pr` branch.

    git_repo(base={"a.py": "..."}, pr={"a.py": "..."}) -> repo path, checked out on `pr`.
    """

    def _make(base: dict[str, str], pr: dict[str, str]) -> Path:
        repo = tmp_path / "repo"
        repo.mkdir()
        for config in (".flake8", "pyproject.toml"):
            (repo / config).write_text((ROOT / config).read_text(encoding="utf-8"), encoding="utf-8")
        _git(repo, "init", "-q", "-b", "main")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Test")
        for name, text in base.items():
            (repo / name).write_text(text, encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
        _git(repo, "checkout", "-q", "-b", "pr")
        for name, text in pr.items():
            (repo / name).write_text(text, encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "pr")
        return repo

    return _make
