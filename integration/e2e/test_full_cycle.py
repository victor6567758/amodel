"""One ticket, the whole cycle, on real services: a demonstration that all the parts work together.

    upload the code -> protect master -> create the issue -> the agent reads it, plans, writes tests
    and code, runs the checks, reviews -> pull request -> GitHub Actions -> automatic merge

Nothing is faked: real GitHub, real Ollama models, real Redis, real settings from .env. Only these are
changed for the run: the target repository (a new throwaway one), the author allowlist (you) and
AUTO_MERGE=true. TARGET_REPO is never touched. The service that gets uploaded is the clean copy in
tests/fixtures/baseline_repo.

Needs: `make up`, the Ollama models, `gh` and a GITHUB_TOKEN with the TEST-ONLY permissions listed in
integration/github_client/test_github_client.py (Administration and Workflows: write).

Run it with:   make test-e2e
Keep the throwaway repository to look at the PR afterwards:   make test-e2e IT_KEEP_REPO=1

The result depends on a real model, so it can fail for model reasons; the output says why.
"""
import dataclasses
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest
from github import Auth, Github, GithubException

from agent.cli import execute_run
from agent.doctor import Doctor
from agent.workspace import Workspace

ROOT = Path(__file__).resolve().parents[2]
SERVICE = ROOT / "tests" / "fixtures" / "baseline_repo"
ISSUE_FILE = SERVICE / "issues" / "01-get-item-by-id.md"
PROTECT_SCRIPT = ROOT / "scripts" / "protect_branch.sh"
BRANCH = "master"
# only names these tests generate themselves: prefix + 8 hex characters
THROWAWAY = re.compile(r"it-(fullcycle|ghclient|ghclient-private)-[0-9a-f]{8}")
# facts the model needs to write a correct test; no checkboxes, so the acceptance criteria stay the same
API_NOTES = ('\n\nTo create an item in a test: POST /items with JSON {"name": "bolt", "quantity": 10, "price": 0.25}. '
             'All three fields are required. The 201 response is the item, including its "id".')


def step(number: int, title: str) -> None:
    print(f"\n=== STEP {number}: {title}", flush=True)


def say(text: str) -> None:
    print(f"    {text}", flush=True)


def delete_leftovers(user) -> None:
    """Remove throwaway repositories that earlier runs left behind (killed run, IT_KEEP_REPO)."""
    for repo in list(user.get_repos(affiliation="owner")):
        if repo.owner.login == user.login and THROWAWAY.fullmatch(repo.name):
            try:
                repo.delete()
                print(f"\n[cleanup] deleted leftover {repo.full_name}")
            except GithubException as exc:
                print(f"\n[cleanup] could not delete {repo.full_name}: HTTP {exc.status}")


def eventually(read, what: str, timeout_s: int = 60):
    """GitHub is eventually consistent: read again until the answer is truthy."""
    deadline = time.time() + timeout_s
    while True:
        try:
            value = read()
            if value:
                return value
        except GithubException:
            pass
        if time.time() > deadline:
            pytest.fail(f"timed out waiting for {what}")
        time.sleep(3)


@pytest.fixture
def throwaway_repo(settings):
    """A new public repository (branch protection is free only there), deleted afterwards."""
    if not settings.github_token:
        pytest.skip("GITHUB_TOKEN is not set in .env")
    if not shutil.which("gh"):
        pytest.skip("the GitHub CLI (gh) is needed to protect the branch")
    doctor = Doctor(settings)           # fail fast, before anything is created on GitHub
    for name, (ok, detail) in (("redis", doctor.check_redis()), ("ollama", doctor.check_ollama()),
                               ("sandbox", doctor.check_sandbox())):
        if not ok:
            pytest.skip(f"{name}: {detail}")

    user = Github(auth=Auth.Token(settings.github_token), retry=None).get_user()
    delete_leftovers(user)
    try:
        repo = user.create_repo(f"it-fullcycle-{uuid.uuid4().hex[:8]}", private=False,
                                description="throwaway repo of the full-cycle test")
    except GithubException as exc:
        pytest.fail(f"cannot create a repository, the token needs the test-only permissions "
                    f"(HTTP {exc.status}: {exc.data})", pytrace=False)
    try:
        yield repo, user.login
    finally:
        if os.getenv("IT_KEEP_REPO"):
            print(f"\n[cleanup] kept {repo.html_url} (delete it yourself)")
        else:
            repo.delete()
            print(f"\n[cleanup] deleted {repo.full_name}")


def test_full_cycle_from_upload_to_merge(throwaway_repo, settings, tmp_path):
    repo, login = throwaway_repo

    step(1, "upload the code")
    upload = tmp_path / "upload"
    shutil.copytree(SERVICE, upload, ignore=shutil.ignore_patterns(
        "__pycache__", ".ruff_cache", ".pytest_cache", "ac_results.json"))
    git = Workspace(upload, repo.full_name, settings.github_token, BRANCH)
    git.git("init", "--quiet", "-b", BRANCH)
    git.git("config", "user.name", "full-cycle-test")
    git.git("config", "user.email", "test@users.noreply.github.com")
    git.git("remote", "add", "origin", f"https://github.com/{repo.full_name}.git")
    git.commit_and_push(BRANCH, "Initial inventory service")
    eventually(lambda: repo.get_branch(BRANCH), "the uploaded branch")
    say(f"the inventory service is now on {BRANCH}: {repo.html_url}")

    step(2, "protect the branch: nothing merges without green CI and the AI reviewer's status")
    subprocess.run([str(PROTECT_SCRIPT), repo.full_name, "auto", BRANCH], check=True, capture_output=True,
                   env={**os.environ, "GH_TOKEN": settings.github_token, "GH_PROMPT_DISABLED": "1"}, timeout=60)
    say("required: lint, security, tests, ac-coverage, ai-review/approved")

    step(3, "create the ticket")
    title, _, body = ISSUE_FILE.read_text().strip().partition("\n")
    issue = repo.create_issue(title=title.removeprefix("Title:").strip(), body=body.strip() + API_NOTES)
    say(f"issue #{issue.number}: {issue.title}")
    say(issue.html_url)

    run_settings = dataclasses.replace(settings, target_repo=repo.full_name, base_branch=BRANCH,
                                       allowed_authors=(login,), auto_merge=True, cache_llm=False)

    step(4, "check the environment (the same checks as `make doctor`)")
    assert Doctor(run_settings).run(), "fix the FAIL lines above"

    step(5, "the agent works the ticket")
    say("read the issue -> plan -> write tests -> write code -> run checks -> review")
    say("-> open a pull request -> wait for GitHub Actions -> merge (AUTO_MERGE=true)")
    say("this takes several minutes on local models")
    result = execute_run(run_settings, issue.number)

    if result["outcome"] != "merged":
        for comment in repo.get_issue(issue.number).get_comments():
            say(f"comment on the issue: {comment.body}")
        # show the test the model wrote: the coder may not change it, so a wrong test fails every attempt
        for path in Path(run_settings.workspace_dir).glob(f"*-{issue.number}-*/tests/test_issue_{issue.number}.py"):
            say(f"--- {path}\n{path.read_text()}")
        pytest.fail(f"not merged: outcome={result['outcome']}, reason={result.get('failure_reason', '')}, "
                    f"pr={result.get('pr_url', '-')}", pytrace=False)

    step(6, "verify on GitHub what really happened")
    pr = repo.get_pull(int(result["pr_url"].rsplit("/", 1)[1]))
    assert pr.merged
    say(f"pull request #{pr.number} is merged: {pr.html_url}")
    say(f"attempts needed: {result['attempts']}; reviewer: {result['review']['summary']}")

    statuses = repo.get_commit(pr.head.sha).get_combined_status().statuses
    assert any(s.context == "ai-review/approved" and s.state == "success" for s in statuses)
    say("status ai-review/approved: success")

    test_file = f"tests/test_issue_{issue.number}.py"
    for path in (test_file, f".ac/issue-{issue.number}.json"):
        assert repo.get_contents(path, ref=BRANCH)
    assert "{item_id}" in repo.get_contents("app/main.py", ref=BRANCH).decoded_content.decode()
    say(f"{BRANCH} now has the new endpoint, {test_file} and the criteria file")

    eventually(lambda: repo.get_issue(issue.number).state == "closed", "the issue to close")
    labels = {label.name for label in repo.get_issue(issue.number).labels}
    assert "ai-done" in labels
    say(f"issue #{issue.number} is closed, labels: {', '.join(sorted(labels))}")
    print("\n=== FULL CYCLE OK", flush=True)
