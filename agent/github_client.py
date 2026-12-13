"""The only module that talks to GitHub's API."""
import time

from github import Auth, Github, GithubException


class GitHubClient:
    def __init__(self, token: str, repo: str, base_branch: str):
        self.api = Github(auth=Auth.Token(token))
        self.repo = self.api.get_repo(repo)
        self.base_branch = base_branch

    def get_issue(self, number: int):
        return self.repo.get_issue(number)

    def comment(self, number: int, text: str) -> None:
        self.repo.get_issue(number).create_comment(text)

    def ensure_label(self, name: str, color: str = "ededed") -> None:
        try:
            self.repo.get_label(name)
        except GithubException:
            self.repo.create_label(name, color)

    def swap_labels(self, number: int, remove: list[str], add: list[str]) -> None:
        issue = self.repo.get_issue(number)
        for label in add:
            self.ensure_label(label)
        for label in remove:
            try:
                issue.remove_from_labels(label)
            except GithubException:
                pass
        issue.add_to_labels(*add)

    def ready_issues(self, label: str = "ai-ready"):
        return list(self.repo.get_issues(state="open", labels=[label]))

    def open_pr(self, branch: str, title: str, body: str):
        return self.repo.create_pull(title=title, body=body, head=branch, base=self.base_branch)

    def set_status(self, sha: str, state: str, description: str, context: str = "ai-review/approved") -> None:
        """A commit status is how the AI reviewer 'votes'. Branch protection can require it.

        (A PR author cannot approve its own PR, so a status is the clean way for one bot token.)
        """
        self.repo.get_commit(sha).create_status(state=state, description=description[:140], context=context)

    def wait_for_ci(self, sha: str, timeout_s: int) -> tuple[bool, str]:
        """Wait until every GitHub Actions workflow run on this commit has finished.

        Uses the Actions API (a fine-grained token needs "Actions: read"). The Checks API cannot be
        read with a fine-grained personal access token.
        """
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            runs = list(self.repo.get_workflow_runs(head_sha=sha))
            if runs and all(r.status == "completed" for r in runs):
                bad = [r.name for r in runs if r.conclusion not in ("success", "skipped", "neutral")]
                return (not bad), ("all checks green" if not bad else f"failed workflows: {', '.join(bad)}")
            time.sleep(15)
        return False, "timed out waiting for CI"

    def merge(self, pr) -> tuple[bool, str]:
        try:
            result = pr.merge(merge_method="squash")
            return result.merged, result.message
        except GithubException as exc:
            return False, f"merge refused by GitHub (branch protection?): {exc.data}"
