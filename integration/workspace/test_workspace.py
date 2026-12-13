"""Integration test for agent/workspace.py: real git, real ruff, bandit and pytest. No models, no Docker.

Only TestRemote uses GitHub: it clones TARGET_REPO, pushes one uniquely named branch and deletes it.
It needs GITHUB_TOKEN (Contents: read and write) from .env and is skipped without it.
No Administration or Workflows permission is needed. Everything else runs on a local copy of
tests/fixtures/baseline_repo.

SANDBOX=none only strips the environment: model-written code still runs as you and could read files
from disk. These tests check what it promises (no token in the environment), not isolation.

    python -m pytest integration/workspace -v -s
"""
import base64
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import ClassVar

import pytest
from github import Auth, Github

from agent.config import load_settings
from agent.security import PolicyViolation
from agent.workspace import PathNotAllowed, Workspace


class WorkspaceSetup:
    """Shared fixtures: a fresh local git repository for every test."""

    BASELINE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "baseline_repo"

    @staticmethod
    def git(root: Path, *args: str) -> str:
        cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args]
        return subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout

    @pytest.fixture
    def ws(self, tmp_path):
        root = tmp_path / "repo"
        shutil.copytree(self.BASELINE, root,
                        ignore=shutil.ignore_patterns("__pycache__", ".*_cache", "ac_results.json"))
        for args in (("init", "-q"), ("add", "-A"), ("commit", "-qm", "baseline")):
            self.git(root, *args)
        return Workspace(root, "owner/unused", "", "main")


class TestChangeTracking(WorkspaceSetup):
    def test_branch_diff_and_file_lists(self, ws):
        assert ws.head_sha() == self.git(ws.root, "rev-parse", "HEAD").strip()
        ws.new_branch("ai/issue-1-x")
        assert ws.git("branch", "--show-current").strip() == "ai/issue-1-x"
        assert ws.changed_files("app/") == []

        (ws.root / "app" / "extra.py").write_text("VALUE = 1\n")
        ws.write_json(".ac/issue-1.json", {"issue": 1})
        assert ws.changed_files("app/") == ["app/extra.py"]
        assert "+VALUE = 1" in ws.staged_diff()
        assert "app/extra.py" in ws.source_files()
        assert not any(f.startswith(".ac/") for f in ws.source_files())

        assert "store" in ws.protected_names()["app/store.py"]
        assert ws.read("app/extra.py") == "VALUE = 1\n"
        assert ws.read("app/extra.py", limit=5) == "VALUE"
        assert ws.read("app/missing.py") == ""

    def test_slugify_and_compact_pytest(self):
        assert Workspace.slugify("Get item by ID!") == "get-item-by-id"
        assert Workspace.slugify("!!!") == "change"
        assert len(Workspace.slugify("a" * 100)) == 40
        assert Workspace.compact_pytest("noise\nE   assert 1 == 2\n1 failed") == "E   assert 1 == 2\n1 failed"


class TestWriteGuardrails(WorkspaceSetup):
    GOOD: ClassVar[dict] = {"path": "app/extra.py", "content": "VALUE = 1\n"}

    def test_allowed_write(self, ws):
        assert ws.write_files([self.GOOD], ("app/",)) == ["app/extra.py"]
        assert ws.read("app/extra.py") == "VALUE = 1\n"

    @pytest.mark.parametrize("path,content,error", [
        ("../evil.py", "x = 1\n", PathNotAllowed),
        ("app/../../evil.py", "x = 1\n", PathNotAllowed),
        ("/tmp/evil.py", "x = 1\n", PathNotAllowed),
        (".github/workflows/ci.yml", "name: x\n", PathNotAllowed),
        ("app/bad.py", "import subprocess\n", PolicyViolation),
        ("app/bad.py", "def broken(:\n", PolicyViolation),
        ("app/store.py", "VALUE = 1\n", PolicyViolation),       # removes existing public names
    ])
    def test_one_bad_file_means_nothing_is_written(self, ws, path, content, error):
        with pytest.raises(error):
            ws.write_files([self.GOOD, {"path": path, "content": content}], ("app/",))
        assert ws.git("status", "--porcelain") == ""

    def test_overwrite_can_be_forbidden(self, ws):
        with pytest.raises(PathNotAllowed, match="already exists"):
            ws.write_files([{"path": "tests/test_baseline.py", "content": "x = 1\n"}], ("tests/",), False)

    @pytest.mark.parametrize("target", ["outside", "other_folder"])
    def test_symlink_cannot_redirect_a_write(self, ws, tmp_path, target):
        destination = tmp_path / "outside" if target == "outside" else ws.root / "scripts"
        destination.mkdir(exist_ok=True)
        (ws.root / "app" / "link").symlink_to(destination, target_is_directory=True)
        with pytest.raises(PathNotAllowed, match="link"):
            ws.write_files([{"path": "app/link/evil.py", "content": "x = 1\n"}], ("app/",))
        assert not (destination / "evil.py").exists()


class TestChecks(WorkspaceSetup):
    """We write both the code and the tests by hand; the check tools give the verdict."""

    PASSING = 'import pytest\n\n\n@pytest.mark.ac("AC-1")\ndef test_ok():\n    assert True\n'

    @staticmethod
    def add(ws, rel: str, content: str) -> None:
        (ws.root / rel).write_text(content)

    def checks(self, ws, test_source: str) -> dict:
        ws.write_json(".ac/issue-1.json", {"issue": 1, "acceptance_criteria": [{"id": "AC-1", "text": "works"}]})
        self.add(ws, "tests/test_issue_1.py", test_source)
        result = ws.run_checks(1)
        print(f"\n  passed={result['passed']} kind={result['kind']!r} ac={result['ac']}")
        if not result["passed"]:
            print(result["report"])
        return result

    def test_good_change_passes(self, ws):
        result = self.checks(ws, self.PASSING)
        assert (result["passed"], result["kind"]) == (True, "")
        assert (result["ac"]["passed"], result["ac"]["total"]) == (1, 1)

    @pytest.mark.parametrize("kind,app_code,test_source", [
        ("lint", "def f():\n    return undefined_name\n", PASSING),
        ("security", "def f(text):\n    return eval(text)\n", PASSING),
        ("tests", "VALUE = 1\n", PASSING.replace("assert True", "assert 1 == 2")),
        ("ac_coverage", "VALUE = 1\n", "def test_unmarked():\n    assert True\n"),
    ])
    def test_bad_change_fails_for_the_right_reason(self, ws, kind, app_code, test_source):
        self.add(ws, "app/extra.py", app_code)
        result = self.checks(ws, test_source)
        assert (result["passed"], result["kind"]) == (False, kind)

    def test_checked_code_does_not_see_the_token(self, ws, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "secret-value")
        probe = self.PASSING.replace("assert True", 'import os\n    assert "GITHUB_TOKEN" not in os.environ')
        assert self.checks(ws, probe)["passed"]


class TestRemote:
    """The only part that talks to GitHub."""

    def test_clone_push_and_token_is_not_stored(self, tmp_path):
        settings = load_settings()
        token = settings.github_token
        if not token or "/" not in settings.target_repo:
            pytest.skip("GITHUB_TOKEN and TARGET_REPO are not set in .env")
        repo = Github(auth=Auth.Token(token)).get_repo(settings.target_repo)
        ws = Workspace(tmp_path / "clone", settings.target_repo, token, settings.base_branch)
        branch = f"it-ws-{uuid.uuid4().hex[:8]}"

        ws.clone()
        assert ws.head_sha() == repo.get_branch(settings.base_branch).commit.sha
        ws.new_branch(branch)
        (ws.root / f"{branch}.txt").write_text("integration test\n")
        try:
            sha = ws.commit_and_push(branch, "test: workspace integration")
            assert repo.get_branch(branch).commit.sha == sha
        finally:
            if any(b.name == branch for b in repo.get_branches()):
                repo.get_git_ref(f"heads/{branch}").delete()
                print(f"\n  [cleanup] deleted branch {branch}")

        secrets = (token.encode(), base64.b64encode(f"x-access-token:{token}".encode()))
        stored = [p for p in (ws.root / ".git").rglob("*")
                  if p.is_file() and any(s in p.read_bytes() for s in secrets)]
        leaked = bool(stored)          # assert on a bool so a failure never prints the token
        assert not leaked, f"token found in: {[p.name for p in stored]}"
