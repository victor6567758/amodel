"""The steps of the workflow. Each node reads the shared state and returns the fields it changes.

The stages live in the :class:`Nodes` class. ``agent/graph.py`` creates one ``Nodes`` per run
(``build_graph(deps)``) and wires its bound methods into the LangGraph state machine, so every
stage - including retries - shares the same ``Deps`` object. There is no module-level singleton:
``Deps`` is per run, and a global instance would only add hidden state.

Every helper lives in the same class: pure functions (parsing acceptance criteria, rendering the
ticket, naming the branch) are ``@staticmethod``; helpers that need the run's dependencies are
private instance methods (``_ask_for_files``, ``_app_files_for_coder``).

Every prompt a model sees lives in a named constant at the top of this file (``*_PROMPT``,
``*_TEMPLATE``, ``*_FEEDBACK``). Keeping prompts out of the method bodies makes them easy to
review, diff and test, and keeps the control flow readable.

The rule of thumb for every node: read the shared ``AgentState``, do one thing, return only the
fields that changed. The graph decides where to go next.
"""
import ast
import os
import re
from dataclasses import dataclass

import ollama
from pydantic import BaseModel, Field

from agent.config import Settings
from agent.github_client import GitHubClient
from agent.llm import LLM
from agent.metrics import RunRecorder
from agent.rag import RepoIndex
from agent.security import UNTRUSTED_NOTE, PolicyViolation, Security
from agent.state import AgentState
from agent.workspace import Workspace

# ------------------------------- prompt constants -----------------------------
# Everything the models read is defined here, once. Templates use str.format() placeholders
# ({n}, {ticket}, ...); untrusted text is always passed in through the already-spotlighted
# ``ticket_block`` helper, never interpolated from raw issue text directly.

MARKED_TEST_EXAMPLE = '''import pytest


@pytest.mark.ac("AC-1")
def test_missing_item_returns_404(client):
    assert client.get("/items/99").status_code == 404
'''

# ---- planner -----------------------------------------------------------------
PLAN_SYSTEM_PROMPT = (
    "You are a senior engineer planning a small change to a FastAPI service. "
    "Be concrete and minimal. Do not write code."
    + UNTRUSTED_NOTE
)

# Appended to PLAN_SYSTEM_PROMPT only in agentic retrieval mode.
PLAN_AGENTIC_NOTE = " You may call search_code and read_file to inspect the repository first."

PLAN_USER_PROMPT = (
    "Files in the repo:\n{tree}\n\nRelevant code:\n{context}\n\n"
    "Ticket:\n{ticket}\n\nProduce the plan."
)

PLAN_AGENTIC_USER_PROMPT = (
    "Files in the repo:\n{tree}\n\nTicket:\n{ticket}\n\nInspect what you need, then plan."
)
# ---- test writer -------------------------------------------------------------
TESTS_SYSTEM_PROMPT = (
    "You write pytest tests for a FastAPI service. Rules:\n"
    "1. Create exactly ONE new file named tests/test_issue_{n}.py. Never modify existing files.\n"
    "2. Every acceptance criterion must have at least one test decorated with "
    '@pytest.mark.ac("AC-n") using that criterion\'s exact id. Import pytest.\n'
    "3. Use the `client` fixture (a FastAPI TestClient) as in the example. Create data through the API.\n"
    "4. Test behaviour described by the criterion, nothing more. Keep lines under 100 characters.\n"
    "5. The feature may already exist or may not exist yet; either way, write the tests the criteria "
    "describe. Never change the contract of an endpoint that already exists. No network, no subprocesses.\n"
    "6. Existing endpoints keep their status codes, listed in the API contract in the user message. "
    "For example, POST /items returns 201, not 200: never assert 200 on the POST that creates a fixture. "
    "Assert the status of the response the criterion is about, not of the setup call."
    + UNTRUSTED_NOTE
)

TESTS_USER_PROMPT = (
    "conftest.py (fixtures):\n```python\n{conftest}\n```\n\n"
    "app/schemas.py (send every required field, with valid values):\n```python\n{schemas}\n```\n\n"
    "API contract - routes that already exist (method, path, status code):\n{contract}\n\n"
    "Existing tests (read-only examples; do NOT modify them):\n{existing_tests}\n\n"
    "Every test MUST be decorated like this (the id is the criterion's id, written exactly):\n"
    "```python\n{example}```\n\n"
    "Existing app code:\n{context}\n\nPlanned approach: {approach}\n\nTicket:\n{ticket}"
)

# Appended when the previous answer missed one or more acceptance criteria.
TESTS_RETRY_PROMPT = (
    "\n\nYour previous tests had no test function decorated with @pytest.mark.ac for: "
    "{missing}. Write one test_ function per criterion."
)

# ---- coder -------------------------------------------------------------------
CODE_SYSTEM_PROMPT = (
    "You are a careful Python/FastAPI engineer. Rules:\n"
    "1. Make the failing tests pass by changing code under app/ ONLY. Never edit tests, config or CI.\n"
    "2. Return the COMPLETE content of every file you create or modify, not a diff.\n"
    "3. Keep existing behaviour working. Make the smallest change that satisfies the criteria.\n"
    "4. Never rename or delete existing names (store, app, models, functions): conftest.py, the tests and other "
    "modules import them. Only add. If a test fails with AttributeError or ImportError for something that does not "
    "exist yet, ADD it in the file where it belongs (for example a new method in app/store.py). Style: ruff, line "
    "length 100, imports sorted. Beware of FastAPI route ordering: fixed paths such as /items/low-stock must be "
    "declared BEFORE /items/{item_id}.\n"
    "5. No subprocess, sockets, network clients, eval/exec, or pickle."
    + UNTRUSTED_NOTE
)

# Stable prefix first (files, plan, tests, protected names, ticket), volatile feedback last, so
# Ollama can reuse its cached prompt prefix on every retry.
CODE_USER_PROMPT = (
    "Files you may change:\n{current}\n\nOther relevant code:\n{context}\n\n"
    "Plan: {approach}\n\nTests you must satisfy:\n{tests}\n\n"
    "Names that conftest.py and the tests import (keep them exactly as they are):\n{protected}\n\n"
    "Ticket:\n{ticket}{feedback}"
)

CODE_REVIEW_FEEDBACK = "\n\nA code reviewer rejected your last version:\n{comments}"

CODE_CHECKS_FEEDBACK = "\n\nYour last version failed the checks ({kind}):\n{report}"

# ---- reviewer ---------------------------------------------------------------
REVIEW_SYSTEM_PROMPT = (
    "You are a strict but fair code reviewer. You see only the ticket, the diff and the check results. "
    "Block ONLY for: an acceptance criterion not truly satisfied, a real bug, a security problem, "
    "missing input validation, a test that does not test what its criterion says, or changes unrelated "
    "to the ticket. Never block for style or naming - ruff handles style. If you block, every comment "
    "must be concrete and fixable."
    + UNTRUSTED_NOTE
)

REVIEW_USER_PROMPT = (
    "Automated checks: all passed ({passed}/{total} criteria).\n\n"
    "Diff:\n```diff\n{diff}\n```\n\nTicket:\n{ticket}"
)

# ---- publish / fail ----------------------------------------------------------
PR_BODY_TEMPLATE = (
    "Closes #{n}\n\n## Acceptance criteria\n{checklist}\n\n"
    "## AI review\n{summary}\n\n---\n"
    "Generated by agentic-dev-flow. Coder: `{coder}`, reviewer: `{reviewer}`, attempts: {attempts}."
)

FAIL_COMMENT_TEMPLATE = (
    "The agent could not complete this ticket (reason: `{reason}`, attempts: {attempts}).{detail}"
)
FAIL_DETAIL_CHECKS = "\n\nLast check output:\n```\n{report}\n```"
FAIL_DETAIL_REVIEW = "\n\nLast review comments:\n{comments}"
FAIL_DETAIL_TEST_GENERATION = "\n\nThe test writer did not produce a marked test for every acceptance criterion."
FAIL_DETAIL_NO_ACCEPTANCE_CRITERIA = (
    "\n\nAdd a section `## Acceptance criteria` with a checklist (`- [ ] ...`) and re-label the issue."
)

# ---- guardrail retry note ----------------------------------------------------
ASK_FOR_FILES_RETRY = "\n\nYour previous answer was rejected: {problem}"
# --------------------------- dependencies & models ----------------------------
@dataclass
class Deps:
    """Everything a node needs at runtime, built once per ticket by ``agent/cli.py``.

    Nodes read this object but never mutate it, which keeps every stage easy to test with
    fakes (a scripted LLM, a recording GitHub client, a local Workspace, a real RunRecorder).
    """

    settings: Settings
    llm: LLM
    workspace: Workspace
    github: GitHubClient
    recorder: RunRecorder
    index: RepoIndex | None
    dry_run: bool


class Plan(BaseModel):
    """Planner output: a short approach plus the existing files it expects to change."""

    approach: str = Field(description="3-6 sentences: what to change and why, no code")
    files_to_modify: list[str] = Field(description="existing files under app/ that must change")


class FileEdit(BaseModel):
    """One complete file, as returned by the coder and test writer (never a diff)."""

    path: str
    content: str = Field(description="the COMPLETE new content of the file")


class FilesOut(BaseModel):
    """The answer shape for every stage that creates or rewrites files."""

    files: list[FileEdit]


class Review(BaseModel):
    """Reviewer verdict: approved or not, a summary, and concrete blocking comments."""

    approved: bool
    summary: str
    blocking_comments: list[str] = Field(description="concrete problems that must be fixed; empty if approved")


class GuardrailExhausted(RuntimeError):
    """The model kept producing files that a guardrail rejects."""


# ----------------------------------- nodes ------------------------------------
class Nodes:
    """The workflow stages, bound to one :class:`Deps` instance.

    ``build_graph`` creates exactly one ``Nodes`` per run and wires its bound methods into the
    LangGraph state machine, so every stage - including every retry of ``code``, ``checks`` and
    ``review`` - reuses the same object.

    There is deliberately no module-level singleton: ``Deps`` is per run (the CLI builds one per
    issue, every test builds its own), and a global instance would have to be rebound before each
    run, leaking state between runs and making tests order-dependent. One instance per graph has
    the same effect with explicit ownership.

    Public methods are the graph stages and return a partial state update. Helpers that depend
    only on their arguments are ``@staticmethod`` (nothing to store); helpers that need the run's
    dependencies are private instance methods.
    """

    def __init__(self, deps: Deps):
        self.deps = deps

    # ---- public methods ----------------------------------------------------

    def intake(self, s: AgentState) -> dict:
        """Read the issue, decide whether we may act on it, and prepare the ticket.

        Steps:
            1. Load the issue through ``GitHubClient``.
            2. Refuse untrusted authors before any model call: anyone can open an issue on a
               public repository, and an issue is an instruction channel.
            3. Parse the acceptance criteria deterministically (no model involved).
            4. Create the ``ai/issue-<n>-<slug>`` branch and move the label from ai-ready to
               ai-in-progress.

        Returns:
            The state update. On refusal the branch is not created and ``failure_reason`` tells
            the graph to route to ``fail`` instead of ``plan``.
        """
        issue = self.deps.github.get_issue(s["issue_number"])
        author = getattr(getattr(issue, "user", None), "login", None)
        empty = {"issue_title": "", "issue_body": "", "acs": [], "attempts": 0}
        # Security: anyone can open an issue on a public repo, and an issue is an instruction channel.
        if not Security.is_trusted_author(author, self.deps.settings.allowed_authors):
            self.deps.recorder.audit("untrusted_author_refused", author=author, allowed=list(self.deps.settings.allowed_authors))
            return {**empty, "failure_reason": "untrusted_author"}
        acs = self.parse_acceptance_criteria(issue.body)
        self.deps.recorder.set(ac_total=len(acs))
        update = {"issue_title": issue.title, "issue_body": issue.body or "", "acs": acs, "attempts": 0}
        if not acs:
            update["failure_reason"] = "no_acceptance_criteria"
            return update
        update["branch"] = self.branch_name({"issue_number": s["issue_number"], "issue_title": issue.title})
        self.deps.workspace.new_branch(update["branch"])
        if not self.deps.dry_run:
            self.deps.github.swap_labels(s["issue_number"], ["ai-ready"], ["ai-in-progress"])
        return update

    def plan(self, s: AgentState) -> dict:
        """Find relevant code and ask the planner for an approach and the files to change.

        Three retrieval modes (``RETRIEVAL`` in .env):

        * ``stuff``   - put the whole (small) repository in the prompt;
        * ``rag``     - retrieve the nearest chunks from the Chroma index;
        * ``agentic`` - let the model call read-only tools itself; fall back to ``rag`` when the
          model does not support tool calls.

        Returns only what the coder and test writer need: the packed context, the plan text and
        the planner's file list filtered to files that really exist under ``app/``.
        """
        mode, budget = self.deps.settings.retrieval, self.deps.settings.context_budget_tokens
        tree = "\n".join(self.deps.workspace.source_files())
        with self.deps.recorder.stage("plan"):
            query = s["issue_title"] + "\n" + self.ac_text(s["acs"])
            context, result = "", None
            if mode == "agentic":
                try:
                    result, context = self._plan_with_tools(
                        s,
                        PLAN_SYSTEM_PROMPT + PLAN_AGENTIC_NOTE,
                        PLAN_AGENTIC_USER_PROMPT.format(tree=tree, ticket=self.ticket_block(s)))
                except ollama.ResponseError as exc:           # the model has no tool support: degrade gracefully
                    self.deps.recorder.audit("agentic_unavailable", model=self.deps.settings.planner_model, error=str(exc)[:200])
                    mode = "rag"
                if result is not None and not context:
                    context = RepoIndex.pack(self.deps.index.retrieve(query), budget)
            if result is None:
                context = (RepoIndex.pack(self.deps.index.retrieve(query), budget) if mode == "rag" and self.deps.index
                           else RepoIndex.stuff_context(self.deps.workspace, budget))
                result = self.deps.llm.ask(
                    self.deps.settings.planner_model, PLAN_SYSTEM_PROMPT,
                    PLAN_USER_PROMPT.format(tree=tree, context=context, ticket=self.ticket_block(s)),
                    Plan, stage="plan")
        files = [f for f in result.files_to_modify if f.startswith("app/") and (self.deps.workspace.root / f).is_file()]
        return {"context": context, "approach": result.approach, "files_to_modify": files}

    def write_tests(self, s: AgentState) -> dict:
        """Ask the model for pytest tests first, one marked test per acceptance criterion.

        Tests are derived from the criteria, not from the code, so the coder cannot define its
        own success bar. The prompt also carries the existing API contract and test files, so a
        setup call cannot be mistaken for the behaviour under test (a ``POST /items`` fixture
        answers 201, not 200). After each answer the written files are parsed with ``marked_ac_ids``;
        while a criterion is missing, the model gets the list of missing ids and tries again.
        If tests are still missing after three tries the node stops with ``test_generation``:
        the coder may not edit ``tests/``, so retrying it could never help.
        """
        with self.deps.recorder.stage("tests"):
            system = TESTS_SYSTEM_PROMPT.replace("{n}", str(s["issue_number"]))
            # Stable material first (fixtures, example), ticket-specific material last:
            # this keeps Ollama's cached prompt prefix reusable between retries.
            user = TESTS_USER_PROMPT.format(
                conftest=self.deps.workspace.read("conftest.py"),
                schemas=self.deps.workspace.read("app/schemas.py"),
                contract=self._api_contract() or "(no routes found under app/)",
                existing_tests=self._existing_tests_for_writer() or "(no existing tests)",
                example=MARKED_TEST_EXAMPLE, context=s["context"], approach=s["approach"],
                ticket=self.ticket_block(s))
            self.deps.workspace.write_json(f".ac/issue-{s['issue_number']}.json",
                            {"issue": s["issue_number"], "acceptance_criteria": s["acs"]})
            tries, written, missing = 3, [], []
            for _ in range(tries):
                for p in written:                 # remove the rejected file so it can be created again
                    (self.deps.workspace.root / p).unlink(missing_ok=True)
                try:
                    written = self._ask_for_files(self.deps.settings.coder_model, system, user, ("tests/",), False,
                                                  "tests")
                except GuardrailExhausted:
                    self.deps.recorder.audit("tests_incomplete", missing=[a["id"] for a in s["acs"]])
                    return {"failure_reason": "test_generation"}
                marked = set().union(*(self.marked_ac_ids(self.deps.workspace.read(p)) for p in written if p.endswith(".py")))
                missing = [a["id"] for a in s["acs"] if a["id"] not in marked]
                if not missing:
                    break
                print(f"    tests rejected: no test marked for {', '.join(missing)}")
                user += TESTS_RETRY_PROMPT.format(missing=", ".join(missing))
            if missing:      # stop here: the coder cannot edit tests/, so retrying it could never succeed
                self.deps.recorder.audit("tests_incomplete", missing=missing)
                return {"failure_reason": "test_generation"}
        return {}

    def code(self, s: AgentState) -> dict:
        """Ask the coder model to make the failing tests pass, retrying with feedback.

        The prompt is assembled with a stable prefix (files, plan, tests, protected names,
        ticket) and the volatile feedback last, so Ollama can reuse its cached prompt prefix on
        every retry. From ``ESCALATE_AFTER`` attempts on, the escalation model is used (model
        cascade: cheap first, strong only when the cheap model keeps failing).

        Returns:
            The new attempt counter, or - when every file the model produced was rejected by a
            guardrail - a failed attempt whose ``checks`` block tells the next round what happened.
        """
        attempt = s.get("attempts", 0) + 1
        self.deps.recorder.set(attempts=attempt)
        print(f"  attempt {attempt} of {self.deps.settings.max_attempts}")
        model = self.deps.settings.coder_model
        # Cascade: a cheap model first, a stronger one only when the cheap one keeps failing (see FrugalGPT).
        if self.deps.settings.escalation_model and attempt >= self.deps.settings.escalate_after:
            model = self.deps.settings.escalation_model
            self.deps.recorder.set(escalated=1)
            self.deps.recorder.audit("escalated", attempt=attempt, model=model)
        with self.deps.recorder.stage("code"):
            current = self._app_files_for_coder(s["files_to_modify"])
            protected = "\n".join(f"- {path} must still define: {', '.join(names)}"
                                  for path, names in self.deps.workspace.protected_names().items())
            tests = "\n\n".join(f"### {p}\n```python\n{self.deps.workspace.read(p)}\n```" for p in self.deps.workspace.changed_files("tests/"))
            feedback = ""
            if s.get("review") and not s["review"].get("approved", True):
                comments = "\n".join(f"- {c}" for c in s["review"]["blocking_comments"])
                feedback += CODE_REVIEW_FEEDBACK.format(comments=comments)
            if s.get("checks") and not s["checks"]["passed"]:
                feedback += CODE_CHECKS_FEEDBACK.format(kind=s["checks"]["kind"], report=s["checks"]["report"])
            user = CODE_USER_PROMPT.format(
                current=current, context=s["context"], approach=s["approach"], tests=tests,
                protected=protected, ticket=self.ticket_block(s), feedback=feedback)
            try:
                self._ask_for_files(model, CODE_SYSTEM_PROMPT, user, ("app/",), True, "code")
            except GuardrailExhausted as exc:     # a failed attempt with the reason as feedback, not a crash
                print(f"    attempt {attempt}: every try was rejected by a guardrail")
                return {"attempts": attempt, "failure_reason": "guardrail",
                        "checks": {"passed": False, "kind": "guardrail", "report": str(exc),
                                   "ac": {"total": len(s["acs"]), "passed": 0}}}
        return {"attempts": attempt}

    def run_checks(self, s: AgentState) -> dict:
        """Run the same tools CI runs: ruff, bandit, pytest and the AC coverage check.

        The verdict is deterministic and comes from the tools, never from a model. On failure
        ``failure_reason`` carries the first failing kind (``lint``, ``security``, ``tests`` or
        ``ac_coverage``) so the graph can route back to the coder with useful feedback.
        """
        with self.deps.recorder.stage("checks"):
            result = self.deps.workspace.run_checks(s["issue_number"])
        self.deps.recorder.set(ac_passed=result["ac"].get("passed", 0))
        self.deps.recorder.audit("checks", passed=result["passed"], kind=result["kind"])
        ac = result["ac"]
        print(f"    checks: {'PASS' if result['passed'] else 'FAIL (' + result['kind'] + ')'}, "
              f"acceptance criteria {ac.get('passed', 0)}/{ac.get('total', 0)}")
        update = {"checks": result}
        if not result["passed"]:
            update["failure_reason"] = result["kind"]
        return update

    def review(self, s: AgentState) -> dict:
        """Ask the reviewer model to judge the diff against the ticket.

        The reviewer sees only the ticket, the (truncated) staged diff and the check summary; it
        can block only for concrete, fixable problems. A rejection with no blocking comment is
        treated as approval: there would be nothing to send back to the coder. A rejected review
        returns ``failure_reason = "review"`` so the graph retries the coder, or fails when the
        attempts are used up.
        """
        with self.deps.recorder.stage("review"):
            diff = self.deps.workspace.staged_diff()[:30000]
            user = REVIEW_USER_PROMPT.format(
                passed=s["checks"]["ac"]["passed"], total=s["checks"]["ac"]["total"], diff=diff,
                ticket=self.ticket_block(s))
            verdict = self.deps.llm.ask(self.deps.settings.reviewer_model, REVIEW_SYSTEM_PROMPT, user, Review, stage="review")
        if not verdict.approved and not verdict.blocking_comments:
            verdict.approved = True               # nothing actionable to send back
        self.deps.recorder.incr("review_rounds")
        self.deps.recorder.audit("review", approved=verdict.approved, comments=len(verdict.blocking_comments))
        print(f"    review: {'APPROVED' if verdict.approved else 'REJECTED'} - {verdict.summary[:120]}")
        update: dict = {"review": verdict.model_dump()}
        if not verdict.approved:
            update["failure_reason"] = "review"
        return update

    def publish(self, s: AgentState) -> dict:
        """Commit, push, open the pull request, set the reviewer status, optionally merge.

        The PR body restates the acceptance criteria as a checked list and includes the AI review
        summary, so a human sees what was validated without reading the logs. When ``AUTO_MERGE``
        is on, the node waits for CI and merges only if it is green. All text that goes to GitHub
        is redacted first, so a leaked token can never be published.
        """
        n, branch = s["issue_number"], s["branch"]
        secrets = (self.deps.settings.github_token,)
        with self.deps.recorder.stage("publish"):
            sha = self.deps.workspace.commit_and_push(branch, f"feat: {s['issue_title']} (#{n})")
            checklist = "\n".join(f"- [x] **{a['id']}** {a['text']}" for a in s["acs"])
            body = PR_BODY_TEMPLATE.format(
                n=n, checklist=checklist, summary=s["review"]["summary"],
                coder=self.deps.settings.coder_model, reviewer=self.deps.settings.reviewer_model, attempts=s["attempts"])
            pr = self.deps.github.open_pr(branch, f"{s['issue_title']} (#{n})", Security.redact(body, secrets))
            self.deps.github.set_status(sha, "success", "AI reviewer approved: " + s["review"]["summary"])
            self.deps.recorder.audit("pr_opened", url=pr.html_url, sha=sha)
            update = {"pr_url": pr.html_url, "status": "pr_open"}
            if self.deps.settings.auto_merge:
                ok, msg = self.deps.github.wait_for_ci(sha, self.deps.settings.ci_timeout_s)
                if ok:
                    merged, msg = self.deps.github.merge(pr)
                    update["status"] = "merged" if merged else "pr_open"
                else:
                    update.update(status="ci_failed", failure_reason="ci")
                self.deps.recorder.audit("merge_attempt", status=update["status"], message=msg[:200])
                self.deps.github.comment(n, Security.redact(f"Pipeline result: {msg} - {pr.html_url}", secrets))
            self.deps.github.swap_labels(n, ["ai-in-progress"], ["ai-done"])
        return update

    def fail(self, s: AgentState) -> dict:
        """Give up on the ticket: comment the reason and relabel it ai-failed.

        An untrusted author gets no visible reaction at all, and in dry-run mode nothing is
        posted. When they exist, the last check output or the reviewer's blocking comments are
        attached, truncated to a size that fits a GitHub comment.
        """
        reason = s.get("failure_reason", "unknown")
        if reason == "untrusted_author":
            return {"status": "failed"}          # stay silent: do not let strangers trigger visible behaviour
        detail = ""
        if reason in ("lint", "security", "tests", "ac_coverage", "guardrail") and s.get("checks"):
            detail = FAIL_DETAIL_CHECKS.format(report=s["checks"]["report"][-2500:])
        elif reason == "review" and s.get("review"):
            comments = "\n".join(f"- {c}" for c in s["review"]["blocking_comments"])
            detail = FAIL_DETAIL_REVIEW.format(comments=comments)
        elif reason == "test_generation":
            detail = FAIL_DETAIL_TEST_GENERATION
        elif reason == "no_acceptance_criteria":
            detail = FAIL_DETAIL_NO_ACCEPTANCE_CRITERIA
        if not self.deps.dry_run:
            text = FAIL_COMMENT_TEMPLATE.format(reason=reason, attempts=s.get("attempts", 0), detail=detail)
            self.deps.github.comment(s["issue_number"], Security.redact(text, (self.deps.settings.github_token,)))
            self.deps.github.swap_labels(s["issue_number"], ["ai-in-progress"], ["ai-failed"])
        return {"status": "failed"}

    # ---- private methods ---------------------------------------------------

    def _ask_for_files(self, model: str, system: str, user: str, prefixes: tuple[str, ...],
                       allow_overwrite: bool, stage: str, tries: int = 3) -> list[str]:
        """Ask the model for files; if a guardrail rejects the answer, tell it why and retry.

        ``Workspace.write_files`` validates every path and the content (no secrets, no banned
        imports/calls, no renaming of imported names). A ``PolicyViolation`` message is fed back
        to the model, so the next attempt can fix the actual problem instead of repeating it.

        Raises:
            GuardrailExhausted: every attempt was rejected. The caller turns this into a failed
                attempt whose reason becomes feedback for the next coder round.
        """
        problem = ""
        for _ in range(tries):
            retry_note = ASK_FOR_FILES_RETRY.format(problem=problem) if problem else ""
            out = self.deps.llm.ask(model, system, user + retry_note, FilesOut, stage=stage)
            try:
                written = self.deps.workspace.write_files([f.model_dump() for f in out.files], prefixes, allow_overwrite)
                self.deps.recorder.audit("files_written", stage=stage, model=model, paths=written)
                return written
            except PolicyViolation as exc:                  # includes PathNotAllowed
                problem = str(exc)
                print(f"    guardrail rejected the model's files: {problem[:160]}")
                self.deps.recorder.audit("policy_violation", stage=stage, model=model, problem=problem[:500])
        raise GuardrailExhausted(f"Model could not produce acceptable files: {problem}")

    def _app_files_for_coder(self, picked: list[str]) -> str:
        """Show the coder every file under ``app/``, not only the planner's picks.

        A change in main.py often needs a new method in store.py; a model that cannot see
        store.py will call a method that does not exist. The planner's files are always shown in
        full; the remaining app files are added while the token budget allows.
        """
        everything = [p for p in self.deps.workspace.source_files() if p.startswith("app/") and p.endswith(".py")]
        ordered = picked + [p for p in everything if p not in picked]
        parts, used, budget = [], 0, self.deps.settings.context_budget_tokens * 3
        for p in ordered:
            block = f"### {p}\n```python\n{self.deps.workspace.read(p)}\n```"
            if p not in picked and used + len(block) > budget:
                continue                   # the planner's files are always shown in full
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def _api_contract(self) -> str:
        """The route table of every module under app/, for the test-writer prompt."""
        blocks = []
        for path in self.deps.workspace.source_files():
            if path.startswith("app/") and path.endswith(".py"):
                routes = self.api_contract(self.deps.workspace.read(path))
                if routes:
                    blocks.append(f"### {path}\n{routes}")
        return "\n\n".join(blocks)

    def _existing_tests_for_writer(self, budget_chars: int = 6000) -> str:
        """Existing tests as read-only examples of the API's real contract and style.

        The RAG index deliberately leaves ``tests/`` out, so without this section the test writer
        never sees, for example, that ``POST /items`` returns 201. The baseline tests come first;
        the rest are added while the character budget allows.
        """
        paths = [p for p in self.deps.workspace.source_files()
                 if p.startswith("tests/") and p.endswith(".py")]
        paths.sort(key=lambda p: (not p.endswith("/test_baseline.py"), p))
        parts, used = [], 0
        for path in paths:
            block = f"### {path}\n```python\n{self.deps.workspace.read(path)}\n```"
            if used + len(block) > budget_chars:
                continue
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def _plan_with_tools(self, s: AgentState, system: str, user: str) -> tuple[Plan, str]:
        """Agentic retrieval: the model decides what to look up.

        The tools are read-only (``search_code`` against the Chroma index, ``read_file`` against
        the workspace) and the loop is capped by ``TOOL_MAX_STEPS`` in ``LLM.ask_with_tools``.
        Every result the tools return is collected so the inspected context can be packed into
        the token budget afterwards.
        """
        gathered: list[str] = []
        known_files = set(self.deps.workspace.source_files())

        def search_code(query: str) -> str:
            """Search the repository for code relevant to a query.

            Args:
                query: what you are looking for, in plain words
            """
            text = "\n\n".join(self.deps.index.retrieve(query, k=3))
            gathered.append(text)
            return text

        def read_file(path: str) -> str:
            """Read one file of the repository.

            Args:
                path: repository relative path, for example app/main.py
            """
            rel = os.path.normpath(path).replace("\\", "/")
            if rel not in known_files:          # traversal and unknown paths are refused
                return "file not found"
            text = self.deps.workspace.read(rel, limit=8000)
            gathered.append(f"### {rel}\n```python\n{text}\n```")
            return text

        plan = self.deps.llm.ask_with_tools(self.deps.settings.planner_model, system, user, [search_code, read_file], Plan,
                                    stage="plan", max_steps=self.deps.settings.tool_max_steps)
        return plan, RepoIndex.pack(gathered, self.deps.settings.context_budget_tokens)

    # ---- static methods ----------------------------------------------------

    @staticmethod
    def parse_acceptance_criteria(body: str) -> list[dict]:
        """Extract the acceptance criteria from an issue body, deterministically.

        A Markdown heading ``## Acceptance criteria`` (any level 1-4) starts the section; the
        checklist items below it (``- [ ] text`` or ``- [x] text``) are the criteria. Reading stops
        at the next heading and ids are assigned in order: ``AC-1``, ``AC-2``, ...

        Deterministic on purpose: never ask an LLM to do what a regex can do reliably.

        Returns:
            ``[{"id": "AC-1", "text": "..."}, ...]``; an empty list when the section is missing.
        """
        body = (body or "").replace("\r\n", "\n")
        m = re.search(r"^#{1,4}\s*acceptance criteria\s*$(.*?)(?=^#{1,4}\s|\Z)", body,
                      re.IGNORECASE | re.MULTILINE | re.DOTALL)
        section = m.group(1) if m else ""
        items = re.findall(r"^\s*[-*]\s*\[[ xX]\]\s*(.+?)\s*$", section, re.MULTILINE)
        return [{"id": f"AC-{i}", "text": t} for i, t in enumerate(items, 1)]

    @staticmethod
    def marked_ac_ids(source: str) -> set[str]:
        """AC ids that sit on tests pytest will really collect.

        The source is parsed as Python, so an id in a comment, a docstring or on a plain helper
        does not count. Only ``test*`` functions and methods of ``Test*`` classes are inspected;
        a test inside a class inherits the class-level markers, exactly like pytest does at
        runtime.

        Returns:
            The set of ids found, e.g. ``{"AC-1", "AC-2"}``.
        """
        found: set[str] = set()

        def ids(node) -> set[str]:
            """The AC ids on one decorator list, e.g. ``@pytest.mark.ac("AC-1")``."""
            out = set()
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and ast.unparse(dec.func) == "pytest.mark.ac"
                        and dec.args and isinstance(dec.args[0], ast.Constant)):
                    out.add(dec.args[0].value)
            return out

        def visit(body, inherited: set[str]) -> None:
            """Walk a module or class body, carrying class-level markers down to its tests."""
            for node in body:
                if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                    visit(node.body, inherited | ids(node))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                    found.update(inherited | ids(node))

        visit(ast.parse(source).body, set())
        return found

    @staticmethod
    def api_contract(source: str) -> str:
        """Render the routes a module declares, with the status code each one returns.

        The test writer must know the contract of endpoints that already exist: a setup call to
        ``POST /items`` answers 201, not 200, and a test that asserts 200 there can never pass.
        Parsed from the source so the contract is exact and stable, like
        ``parse_acceptance_criteria`` and ``marked_ac_ids``.

        Returns:
            One ``- METHOD path -> status (handler)`` line per route; an empty string when the
            module declares none.
        """
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return ""
        routes = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)):
                    continue
                method = dec.func.attr
                if method not in ("get", "post", "put", "patch", "delete", "head", "options"):
                    continue
                path = next((a.value for a in dec.args
                             if isinstance(a, ast.Constant) and isinstance(a.value, str)), None)
                status, response = "200", ""
                for kw in dec.keywords:
                    if (kw.arg == "path" and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)):
                        path = kw.value.value
                    elif kw.arg == "status_code":
                        status = ast.unparse(kw.value)
                    elif kw.arg == "response_model":
                        response = f", response_model={ast.unparse(kw.value)}"
                if path is not None:
                    routes.append(f"- {method.upper()} {path} -> {status} ({node.name}{response})")
        return "\n".join(routes)

    @staticmethod
    def ac_text(acs: list[dict]) -> str:
        """Render the criteria as one bullet per line; the output is stable for prompt caching."""
        return "\n".join(f"- {a['id']}: {a['text']}" for a in acs)

    @staticmethod
    def ticket_block(s: AgentState) -> str:
        """The ticket as it enters every prompt, always spotlighted.

        The ticket is third-party text, so it is wrapped by ``Security.spotlight`` and the model
        is told to treat it as data. This is the only way raw issue text reaches a prompt.
        """
        return Security.spotlight(f"Title: {s['issue_title']}\n\n{s['issue_body']}\n\n"
                         f"Acceptance criteria:\n{Nodes.ac_text(s['acs'])}")

    @staticmethod
    def branch_name(s: AgentState) -> str:
        """Deterministic branch name for a ticket: ``ai/issue-<n>-<slug>``."""
        return f"ai/issue-{s['issue_number']}-{Workspace.slugify(s['issue_title'])}"
