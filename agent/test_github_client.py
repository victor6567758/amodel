"""Integration test for agent/github_client.py and scripts/protect_branch.sh against the real GitHub API.
No models, no Redis. Needs bash and the GitHub CLI (`gh`); the script gets the test token as GH_TOKEN.

Deterministic: fixed inputs, exact expected answers. Only the throwaway repository name is unique per run.

What it does
    1. PREFLIGHT  creates a PUBLIC throwaway repository (branch protection is free only there) and tries
                  every permission the tests need. If anything is missing, the run stops and lists it.
    2. TESTS      exercise every method of GitHubClient and the branch protection script.
    3. CLEANUP    deletes the repositories (also when something fails) and checks they are gone.

TARGET_REPO is never touched.

TEST-ONLY PERMISSIONS
    The application and the learning article do NOT need Administration or Workflows. Never give them
    to the agent for normal runs. Only this integration test needs them:
      Administration: write   create and delete the throwaway repositories, set branch protection
      Workflows: write        add a small CI workflow to the throwaway repository for wait_for_ci
    It also needs repository access "All repositories", because the repositories are new on each run.

    The test reads GITHUB_TOKEN from .env. Grant these permissions only while testing and remove them
    afterwards. The other permissions it needs: Contents, Issues, Pull requests, Commit statuses
    (read and write), Actions and Metadata (read). A classic token needs repo, delete_repo, workflow.

Run by hand from the project root (takes a few minutes, it waits for real GitHub Actions runs):

    python -m pytest integration/github_client -v -s

CI_TEST_TIMEOUT_S (default 600) limits the wait for each workflow run.
"""
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from github import Auth, Github, GithubException

from agent.config import load_settings
from agent.github_client import GitHubClient

REPO_PREFIX = "it-ghclient-"
PROTECT_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "protect_branch.sh"
REQUIRED = ["lint", "security", "tests", "ac-coverage", "ai-review/approved"]     # as in the script
WORKFLOW_PATH = ".github/workflows/it-ci.yml"
# Runs on pull requests only, so a commit on the default branch never has a run (used for the timeout case).
# The result depends on one thing: a file called FAIL in the branch makes it fail.
WORKFLOW = """name: it-ci
on: pull_request
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    timeout-minutes: 5
    steps:
      - uses: actions/checkout@v4
      - run: test ! -f FAIL
"""


def step(title: str) -> None:
    print(f"\n=== {title}")


def eventually(read, ok, what: str, timeout_s: int = 60):
    """GitHub is eventually consistent: read again until the answer is the expected one, or fail."""
    deadline = time.time() + timeout_s
    while True:
        value = read()
        if ok(value):
            return value
        if time.time() > deadline:
            pytest.fail(f"timed out waiting for {what}; last value: {value!r}")
        time.sleep(2)


@dataclass
class Sandbox:
    client: GitHubClient
    ci_timeout_s: int
    token: str = field(repr=False)

    @property
    def repo(self):
        return self.client.repo

    def branch_with_files(self, branch: str, files: dict[str, str]) -> str:
        """Create a branch from the base branch, commit the files, return the head sha."""
        base_sha = self.repo.get_branch(self.client.base_branch).commit.sha
        self.repo.create_git_ref(f"refs/heads/{branch}", base_sha)
        for path, content in files.items():
            sha = self.repo.create_file(path, f"add {path}", content, branch=branch)["commit"].sha
        return sha

    def labels_of(self, number: int) -> set[str]:
        return {label.name for label in self.client.get_issue(number).labels}


# ------------------------------------------------------------------------------- permissions preflight
def check_permissions(repo, default_branch: str) -> list[str]:
    """Try each permission for real in the throwaway repo. Returns every problem found, not only the first."""
    problems: list[str] = []

    def attempt(permission: str, action):
        try:
            result = action()
            print(f"  [ok]   {permission}")
            return result if result is not None else True
        except GithubException as exc:
            message = exc.data.get("message") if isinstance(exc.data, dict) else exc.data
            print(f"  [FAIL] {permission}: {exc.status} {message}")
            problems.append(f"{permission} (HTTP {exc.status}: {message})")
            return None

    base = attempt("Contents: read", lambda: repo.get_branch(default_branch).commit.sha)
    if base is None:
        return problems + ["remaining permissions not checked: the new repository cannot be read"]

    def write_probe_branch():
        repo.create_git_ref("refs/heads/preflight", base)
        return repo.create_file("preflight.txt", "preflight", "x\n", branch="preflight")["commit"].sha

    def label_round_trip():
        repo.create_label("preflight", "ededed").delete()

    def open_and_close_pr():
        pr = repo.create_pull(title="preflight", body="", head="preflight", base=default_branch)
        pr.edit(state="closed")

    sha = attempt("Contents: write", write_probe_branch)
    attempt("Issues: read and write", label_round_trip)
    if sha:
        attempt("Pull requests: read and write", open_and_close_pr)   # before the workflow exists: no CI run
        attempt("Commit statuses: write",
                lambda: repo.get_commit(sha).create_status(state="success", context="preflight") and None)
        attempt("Commit statuses: read", lambda: repo.get_commit(sha).get_combined_status().state)
    else:
        problems.append("Pull requests and Commit statuses not checked: they need Contents: write")
    attempt("Actions: read", lambda: repo.get_workflow_runs().totalCount)
    attempt("Workflows: write",
            lambda: repo.create_file(WORKFLOW_PATH, "add workflow", WORKFLOW, branch=default_branch) and None)
    return problems


@pytest.fixture(scope="module")
def sandbox():
    settings = load_settings()      # reads .env
    token = settings.github_token
    if not token:
        pytest.skip("GITHUB_TOKEN is not set in .env")

    # retry=None for create/delete: a retried POST after a lost answer would report "name already exists"
    gh = Github(auth=Auth.Token(token), retry=None)
    step("PREFLIGHT: permissions")
    try:
        user = gh.get_user()
        login = user.login
    except GithubException as exc:
        pytest.fail(f"GitHub rejected the token (HTTP {exc.status}): expired or wrong?", pytrace=False)

    scopes = gh.oauth_scopes        # set for classic tokens only, None for fine-grained ones
    print(f"  user: {login}, token type: {'classic ' + str(scopes) if scopes else 'fine-grained'}")
    if scopes:
        missing = {"repo", "delete_repo", "workflow"} - set(scopes)
        if missing:                 # without delete_repo we could create a repo we cannot remove
            pytest.fail(f"classic token is missing scopes: {', '.join(sorted(missing))}", pytrace=False)

    if not shutil.which("gh") or not shutil.which("bash"):
        pytest.fail("bash and the GitHub CLI (gh) are needed for scripts/protect_branch.sh", pytrace=False)

    name = REPO_PREFIX + uuid.uuid4().hex[:8]
    try:
        created = user.create_repo(name, private=False, auto_init=True, description="throwaway test repo")
    except GithubException as exc:
        pytest.fail(f"cannot create a repository: needs Administration: write and access to 'All repositories' "
                    f"(HTTP {exc.status}: {exc.data})", pytrace=False)
    full_name = created.full_name
    print(f"  [ok]   Administration: write, created {full_name}")

    try:
        eventually(lambda: _branch_exists(created, created.default_branch), bool, "the initial commit")
        problems = check_permissions(created, created.default_branch)
        if problems:
            pytest.fail("missing permissions, no test was started:\n  - " + "\n  - ".join(problems),
                        pytrace=False)
        created.get_git_ref("heads/preflight").delete()
        client = GitHubClient(token, full_name, created.default_branch)     # the class under test
        yield Sandbox(client, int(os.getenv("CI_TEST_TIMEOUT_S", "600")), token)
    finally:
        step("CLEANUP")
        try:
            created.delete()        # only ever the repository created above
        except GithubException as exc:
            pytest.fail(f"COULD NOT DELETE {full_name}, remove it by hand: HTTP {exc.status} {exc.data}",
                        pytrace=False)
        eventually(lambda: _repo_status(gh, full_name), lambda s: s == 404, f"{full_name} to disappear")
        print(f"  [cleanup] deleted repository {full_name} (verified: 404)")


def _branch_exists(repo, branch: str) -> bool:
    try:
        repo.get_branch(branch)
        return True
    except GithubException:
        return False


def _repo_status(gh: Github, full_name: str) -> int:
    try:
        gh.get_repo(full_name)
        return 200
    except GithubException as exc:
        return exc.status


# ------------------------------------------------------------------------------------------- the tests
def test_constructor_refuses_bad_token_and_unknown_repo(sandbox):
    with pytest.raises(GithubException) as bad_token:
        GitHubClient("ghp_not_a_real_token", sandbox.repo.full_name, sandbox.client.base_branch)
    with pytest.raises(GithubException) as unknown:
        GitHubClient(load_settings().github_token,
                     sandbox.repo.full_name + "-missing", sandbox.client.base_branch)
    print(f"\n  bad token -> {bad_token.value.status}, unknown repo -> {unknown.value.status}")
    assert bad_token.value.status == 401
    assert unknown.value.status == 404


def test_issue_read_and_comment(sandbox):
    number = sandbox.repo.create_issue(title="it: read me", body="line one").number

    step("get_issue")
    issue = sandbox.client.get_issue(number)
    print(f"  #{issue.number} {issue.title!r} state={issue.state}")
    assert (issue.title, issue.body, issue.state) == ("it: read me", "line one", "open")

    step("comment")
    sandbox.client.comment(number, "hello from the integration test")
    comments = eventually(lambda: [c.body for c in sandbox.client.get_issue(number).get_comments()],
                          bool, "the comment")
    assert comments == ["hello from the integration test"]

    with pytest.raises(GithubException) as missing:
        sandbox.client.get_issue(999_999)
    assert missing.value.status == 404


def test_labels_and_ready_issues(sandbox):
    step("ensure_label creates once and does not change an existing label")
    sandbox.client.ensure_label("ai-ready", "0e8a16")
    sandbox.client.ensure_label("ai-ready", "ff0000")
    assert sandbox.repo.get_label("ai-ready").color == "0e8a16"

    ready = sandbox.repo.create_issue(title="it: ready", labels=["ai-ready"]).number
    closed = sandbox.repo.create_issue(title="it: closed", labels=["ai-ready"])
    closed.edit(state="closed")
    sandbox.repo.create_issue(title="it: unlabelled")

    step("ready_issues returns only open issues with the label")

    def ready_numbers():
        return [i.number for i in sandbox.client.ready_issues()]

    eventually(ready_numbers, lambda n: n == [ready], f"ready issues == [{ready}]")

    step("swap_labels removes, creates missing labels and adds; an absent label to remove is ignored")
    sandbox.client.swap_labels(ready, ["ai-ready", "not-there"], ["ai-in-progress"])
    print(f"  labels: {sandbox.labels_of(ready)}")
    assert sandbox.labels_of(ready) == {"ai-in-progress"}
    sandbox.client.swap_labels(ready, ["ai-in-progress"], ["ai-done"])
    assert sandbox.labels_of(ready) == {"ai-done"}
    eventually(ready_numbers, lambda n: n == [], "no ready issues")


def test_commit_status_can_be_set_and_read(sandbox):
    sha = sandbox.branch_with_files("it/status", {"status.txt": "x\n"})
    commit = sandbox.repo.get_commit(sha)

    for state, combined in (("pending", "pending"), ("success", "success"),
                            ("failure", "failure"), ("error", "failure")):
        step(f"set_status {state}")
        sandbox.client.set_status(sha, state, f"it {state}")
        read = eventually(commit.get_combined_status,
                          lambda c, expected=state: [s.state for s in c.statuses] == [expected], f"status {state}")
        print(f"  context={read.statuses[0].context} state={read.statuses[0].state} combined={read.state}")
        assert read.statuses[0].context == "ai-review/approved"
        assert read.statuses[0].description == f"it {state}"
        assert read.state == combined

    step("custom context, and a long description is cut to 140 characters")
    sandbox.client.set_status(sha, "success", "d" * 200, context="it/custom")
    read = eventually(commit.get_combined_status,
                      lambda c: any(s.context == "it/custom" for s in c.statuses), "custom context")
    assert [s.description for s in read.statuses if s.context == "it/custom"] == ["d" * 140]


def _open_pr(sandbox, branch: str, files: dict[str, str]):
    sha = sandbox.branch_with_files(branch, files)
    pr = sandbox.client.open_pr(branch, f"it: {branch}", "opened by the integration test")
    print(f"  opened #{pr.number} {pr.html_url}")
    assert (pr.state, pr.head.ref, pr.base.ref, pr.head.sha) == ("open", branch, sandbox.client.base_branch, sha)
    return pr, sha


def test_green_ci_then_merge(sandbox):
    step("open_pr")
    pr, sha = _open_pr(sandbox, "it/green", {"green.txt": "ok\n"})
    step("wait_for_ci on a passing branch")
    result = sandbox.client.wait_for_ci(sha, sandbox.ci_timeout_s)
    print(f"  {result}")
    assert result == (True, "all checks green")

    step("merge")
    merged, message = sandbox.client.merge(pr)
    print(f"  merged={merged}: {message}")
    assert merged is True
    after = sandbox.repo.get_pull(pr.number)
    assert after.merged and after.state == "closed"
    assert sandbox.repo.get_contents("green.txt", ref=sandbox.client.base_branch).decoded_content == b"ok\n"


def test_red_ci_is_reported(sandbox):
    pr, sha = _open_pr(sandbox, "it/red", {"FAIL": "this file makes it-ci fail\n"})
    step("wait_for_ci on a failing branch")
    result = sandbox.client.wait_for_ci(sha, sandbox.ci_timeout_s)
    print(f"  {result}")
    assert result == (False, "failed workflows: it-ci")
    pr.edit(state="closed")        # never merge it: FAIL must not reach the base branch


def test_wait_for_ci_times_out_when_there_is_no_run(sandbox):
    sha = sandbox.repo.get_branch(sandbox.client.base_branch).commit.sha
    assert sandbox.client.wait_for_ci(sha, timeout_s=1) == (False, "timed out waiting for CI")


def test_refused_merge_is_returned_not_raised(sandbox):
    step("two branches add the same file with different content")
    first, _ = _open_pr(sandbox, "it/clash-a", {"clash.txt": "a\n"})
    second, _ = _open_pr(sandbox, "it/clash-b", {"clash.txt": "b\n"})
    assert sandbox.client.merge(first)[0] is True
    eventually(lambda: sandbox.repo.get_pull(second.number).mergeable, lambda m: m is False, "the conflict")

    merged, message = sandbox.client.merge(second)
    print(f"  merged={merged}: {message}")
    assert merged is False
    assert message.startswith("merge refused by GitHub")
    assert sandbox.repo.get_pull(second.number).state == "open"


# ------------------------------------------------------------------------------ scripts/protect_branch.sh
def _protect(sandbox, mode: str):
    """Run the real script, then read the protection back from GitHub."""
    env = {**os.environ, "GH_TOKEN": sandbox.token, "GH_PROMPT_DISABLED": "1"}
    proc = subprocess.run([str(PROTECT_SCRIPT), sandbox.repo.full_name, mode, sandbox.client.base_branch],
                          check=False, env=env, capture_output=True, text=True, timeout=60)
    print(f"  {proc.stdout.strip().splitlines()[-1:]} rc={proc.returncode}")
    assert proc.returncode == 0, proc.stderr
    protection = sandbox.repo.get_branch(sandbox.client.base_branch).get_protection()
    assert sorted(protection.required_status_checks.contexts) == sorted(REQUIRED)
    assert protection.required_status_checks.strict is False
    assert protection.enforce_admins is True
    return protection


def _wait_state(sandbox, number: int, states: set[str]) -> None:
    eventually(lambda: sandbox.repo.get_pull(number).mergeable_state, lambda s: s in states,
               f"PR #{number} to be {states}")


def test_protect_branch_script_refuses_unknown_mode(sandbox):
    env = {**os.environ, "GH_TOKEN": sandbox.token, "GH_PROMPT_DISABLED": "1"}
    proc = subprocess.run([str(PROTECT_SCRIPT), sandbox.repo.full_name, "humna", sandbox.client.base_branch],
                          check=False, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and "unknown mode" in proc.stderr
    assert sandbox.repo.get_branch(sandbox.client.base_branch).protected is False


def test_protect_branch_script(sandbox):
    branch = sandbox.repo.get_branch(sandbox.client.base_branch)
    try:
        step("auto mode: the required checks decide")
        assert _protect(sandbox, "auto").required_pull_request_reviews is None
        pr, sha = _open_pr(sandbox, "it/protected-auto", {"auto.txt": "a\n"})
        for context in REQUIRED[:-1]:
            sandbox.client.set_status(sha, "success", "it", context=context)
        _wait_state(sandbox, pr.number, {"blocked"})
        merged, message = sandbox.client.merge(pr)
        print(f"  without {REQUIRED[-1]}: merged={merged}: {message}")
        assert merged is False

        sandbox.client.set_status(sha, "success", "it")          # default context = the AI reviewer's vote
        _wait_state(sandbox, pr.number, {"clean", "unstable"})   # unstable: a non-required run is still going
        assert sandbox.client.merge(sandbox.repo.get_pull(pr.number))[0] is True

        step("human mode: green checks are not enough without one approval")
        reviews = _protect(sandbox, "human").required_pull_request_reviews
        assert reviews.required_approving_review_count == 1
        pr, sha = _open_pr(sandbox, "it/protected-human", {"human.txt": "h\n"})
        for context in REQUIRED:
            sandbox.client.set_status(sha, "success", "it", context=context)
        _wait_state(sandbox, pr.number, {"blocked"})
        merged, message = sandbox.client.merge(pr)
        print(f"  no approval: merged={merged}: {message}")
        assert merged is False
    finally:
        if sandbox.repo.get_branch(branch.name).protected:
            sandbox.repo.get_branch(branch.name).remove_protection()


# NEGATIVE CASE: branch protection on a PRIVATE repository needs a paid plan (GitHub Pro, Team or Enterprise).
# We do not have one, so the script must fail here. That is why the other tests use a public repository.
def test_protect_branch_script_fails_on_private_repo(sandbox):
    gh = Github(auth=Auth.Token(sandbox.token), retry=None)
    repo = gh.get_user().create_repo(REPO_PREFIX + "private-" + uuid.uuid4().hex[:8], private=True, auto_init=True)
    try:
        eventually(lambda: _branch_exists(repo, repo.default_branch), bool, "the initial commit")
        env = {**os.environ, "GH_TOKEN": sandbox.token, "GH_PROMPT_DISABLED": "1"}
        proc = subprocess.run([str(PROTECT_SCRIPT), repo.full_name, "auto", repo.default_branch],
                              check=False, env=env, capture_output=True, text=True, timeout=60)
        print(f"\n  rc={proc.returncode} {proc.stderr.strip()}")
        if proc.returncode == 0:
            pytest.skip("this account has a paid plan: private branch protection works, nothing to refuse")
        assert "Upgrade to GitHub" in proc.stdout + proc.stderr and "403" in proc.stderr
        assert repo.get_branch(repo.default_branch).protected is False
    finally:
        repo.delete()
        eventually(lambda: _repo_status(gh, repo.full_name), lambda s: s == 404, f"{repo.full_name} to disappear")
        print(f"  [cleanup] deleted repository {repo.full_name}")
