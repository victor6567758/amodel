from typing import TypedDict


class AgentState(TypedDict, total=False):
    issue_number: int
    issue_title: str
    issue_body: str
    acs: list[dict]            # [{"id": "AC-1", "text": "..."}]
    context: str               # retrieved code the models may need
    approach: str              # planner output
    files_to_modify: list[str]
    attempts: int              # how many times the coder has run
    checks: dict               # last result of ruff + pytest + AC coverage
    review: dict               # last reviewer verdict
    failure_reason: str
    status: str                # running | ready | pr_open | merged | ci_failed | failed
    branch: str
    pr_url: str
